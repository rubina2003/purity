import React, { useEffect, useRef, useState } from 'react';
import { DROPLET_CONFIG } from '../../config/physicsConstants';
import './DropletCanvas.css';

const VERT_SHADER = `#version 300 es
precision highp float;
in vec2 a_position;
void main() {
  gl_Position = vec4(a_position, 0.0, 1.0);
}
`;

const DROPLET_RAYMARCH_FRAG = `#version 300 es
precision highp float;

uniform vec2 u_resolution;
uniform float u_time;
uniform vec2 u_offset;
uniform vec2 u_tilt;
uniform vec4 u_modesA;
uniform vec2 u_modesB;
uniform float u_ior;
uniform float u_scale;
uniform float u_dispersion;
uniform int u_raymarchSteps;
uniform int u_chordSteps;
uniform int u_maxSatellites;
uniform vec4 u_satellites[4];

out vec4 outColor;

float smin(float a, float b, float k) {
  float h = clamp(0.5 + 0.5 * (b - a) / max(k, 0.0001), 0.0, 1.0);
  return mix(b, a, h) - k * h * (1.0 - h);
}

float sdRoundCone(vec3 p, float r1, float r2, float h) {
  vec2 q = vec2(length(p.xz), p.y);
  float b = (r1 - r2) / h;
  float a = sqrt(max(1.0 - b * b, 0.0001));
  float k = dot(q, vec2(-b, a));
  if (k < 0.0) return length(q) - r1;
  if (k > a * h) return length(q - vec2(0.0, h)) - r2;
  return dot(q, vec2(a, b)) - r1;
}

float sdDropletScene(vec3 p) {
  vec3 q = (p - vec3(u_offset.x, u_offset.y, 0.0)) / max(u_scale, 0.5);

  float stretch = 1.0 + u_modesB.x;
  q.y /= stretch;
  q.xz *= sqrt(stretch);

  float hNorm = clamp((q.y + 0.28) / 0.85, 0.0, 1.3);
  q.x -= u_tilt.x * hNorm * hNorm * 0.24;
  q.z -= u_tilt.y * hNorm * hNorm * 0.12;

  vec3 conePos = q - vec3(0.0, -0.20, 0.0);
  float d = sdRoundCone(conePos, 0.335, 0.036, 0.64);

  float angle = atan(q.z, q.x);
  float radialEnv = smoothstep(-0.54, -0.08, q.y) * (1.0 - smoothstep(0.18, 0.48, q.y));
  float deform =
      (u_modesA.x * cos(2.0 * angle) + u_modesA.y * sin(2.0 * angle)) * 0.030 +
      (u_modesA.z * cos(3.0 * angle) + u_modesA.w * sin(3.0 * angle)) * 0.018 +
      u_modesB.y * sin(q.y * 7.2 - u_time * 2.8) * 0.006;

  d = (d + deform * (0.45 + 0.55 * radialEnv)) * u_scale;

  for (int i = 0; i < 4; i++) {
    if (i >= u_maxSatellites) break;
    vec4 sat = u_satellites[i];
    if (sat.w > 0.001) {
      float dSat = length(p - sat.xyz) - sat.w;
      d = smin(d, dSat, 0.052);
    }
  }

  return d * 0.88;
}

vec3 calcNormal(vec3 p) {
  const float ep = 0.0015;
  vec2 e = vec2(1.0, -1.0) * 0.57735027;
  return normalize(
    e.xyy * sdDropletScene(p + e.xyy * ep) +
    e.yyx * sdDropletScene(p + e.yyx * ep) +
    e.yxy * sdDropletScene(p + e.yxy * ep) +
    e.xxx * sdDropletScene(p + e.xxx * ep)
  );
}

vec3 sampleLiquidEnv(vec3 dir) {
  vec3 ink       = vec3(0.0196, 0.0431, 0.1647);
  vec3 deepBlue  = vec3(0.0431, 0.1059, 0.4549);
  vec3 royalBlue = vec3(0.1059, 0.2471, 0.8157);
  vec3 sky       = vec3(0.6157, 0.7333, 1.0000);
  vec3 pale      = vec3(0.86, 0.91, 1.00);

  float up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 base = mix(ink, deepBlue, smoothstep(0.08, 0.55, up));
  base = mix(base, royalBlue, smoothstep(0.45, 0.88, up) * 0.72);

  vec3 keyDir = normalize(vec3(-0.48, 0.66, 0.58));
  float keyBox = smoothstep(0.76, 0.96, dot(dir, keyDir));
  base += pale * keyBox * 0.82;

  vec3 rimDir = normalize(vec3(0.64, -0.28, -0.71));
  float rimLight = pow(max(dot(dir, rimDir), 0.0), 5.0);
  base += sky * rimLight * 0.46;

  return base;
}

void main() {
  // Normalize against min(width, height) so droplet geometry NEVER distorts in portrait or landscape
  float minDim = max(min(u_resolution.x, u_resolution.y), 1.0);
  vec2 p = (gl_FragCoord.xy - 0.5 * u_resolution) / (0.5 * minDim);

  // Subtle caustic light pool directly beneath the droplet
  vec2 poolPos = (p - vec2(u_offset.x * 0.75, -0.60)) * vec2(1.0, 3.4);
  float poolDist = length(poolPos);
  float causticPool = exp(-poolDist * poolDist * 10.0) * 0.18;

  vec3 ro = vec3(0.0, 0.05, 2.28);
  vec3 rd = normalize(vec3(p, -1.75));

  float b = dot(ro, rd);
  float c = dot(ro, ro) - 0.95 * 0.95;
  float disc = b * b - c;
  if (disc < 0.0) {
    vec3 glowCol = vec3(0.6157, 0.7333, 1.0) * causticPool;
    outColor = vec4(glowCol * causticPool, causticPool);
    return;
  }

  float t = max(0.0, -b - sqrt(disc));
  float tMax = -b + sqrt(disc);
  bool hit = false;

  for (int i = 0; i < 48; i++) {
    if (i >= u_raymarchSteps) break;
    vec3 pos = ro + rd * t;
    float d = sdDropletScene(pos);
    if (d < 0.0013) {
      hit = true;
      break;
    }
    t += d;
    if (t > tMax) break;
  }

  if (!hit) {
    vec3 glowCol = vec3(0.6157, 0.7333, 1.0);
    outColor = vec4(glowCol * causticPool, causticPool);
    return;
  }

  vec3 hitPos = ro + rd * t;
  vec3 N = calcNormal(hitPos);
  vec3 V = -rd;

  float etaG = 1.0 / u_ior;
  vec3 refrInG = refract(rd, N, etaG);

  float chord = 0.46;
  for (int j = 0; j < 10; j++) {
    if (j >= u_chordSteps) break;
    vec3 insideP = hitPos + refrInG * chord;
    float di = sdDropletScene(insideP);
    if (di > 0.0) break;
    chord += max(0.045, -di * 0.65);
  }
  vec3 exitPos = hitPos + refrInG * chord;
  vec3 exitN = -calcNormal(exitPos);

  vec3 outR = refract(refrInG, exitN, u_ior - u_dispersion);
  vec3 outG = refract(refrInG, exitN, u_ior);
  vec3 outB = refract(refrInG, exitN, u_ior + u_dispersion);
  if (length(outR) < 0.01) outR = reflect(refrInG, exitN);
  if (length(outG) < 0.01) outG = reflect(refrInG, exitN);
  if (length(outB) < 0.01) outB = reflect(refrInG, exitN);

  vec3 refractedCol = vec3(
    sampleLiquidEnv(normalize(outR)).r,
    sampleLiquidEnv(normalize(outG)).g,
    sampleLiquidEnv(normalize(outB)).b
  );

  vec3 absorption = exp(-chord * vec3(1.65, 0.92, 0.18));
  refractedCol *= absorption;

  vec3 keyLight = normalize(vec3(-0.42, 0.68, 0.60));
  float internalCaustic = pow(max(dot(refrInG, -keyLight), 0.0), 4.5)
                        * smoothstep(0.18, -0.34, hitPos.y - u_offset.y);
  refractedCol += vec3(0.62, 0.78, 1.0) * internalCaustic * 0.36;

  float NdotV = clamp(dot(N, V), 0.0, 1.0);
  float F0 = 0.021;
  float fresnel = F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0);

  vec3 reflDir = reflect(rd, N);
  vec3 reflectedCol = sampleLiquidEnv(reflDir);

  vec3 H1 = normalize(keyLight + V);
  float specPrimary = pow(max(dot(N, H1), 0.0), 240.0);
  float specBroad   = pow(max(dot(N, H1), 0.0), 28.0);

  vec3 fillLight = normalize(vec3(0.58, -0.36, 0.72));
  vec3 H2 = normalize(fillLight + V);
  float specRim = pow(max(dot(N, H2), 0.0), 64.0);

  vec3 color = mix(refractedCol, reflectedCol, clamp(fresnel * 1.12, 0.0, 0.94));
  color += vec3(0.95, 0.98, 1.0) * specPrimary * 1.08;
  color += vec3(0.75, 0.84, 1.0) * specBroad * 0.12;
  color += vec3(0.62, 0.74, 1.0) * specRim * 0.28;
  color += vec3(0.75, 0.84, 1.0) * pow(1.0 - NdotV, 4.2) * 0.20;

  float edgeAlpha = smoothstep(0.0, 0.08, NdotV + 0.06);
  outColor = vec4(color * edgeAlpha, edgeAlpha);
}
`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  if (!sh) return null;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

function StaticDropletFallback() {
  return (
    <div className="droplet-fallback" aria-hidden="true">
      <svg viewBox="0 0 220 260" fill="none" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <radialGradient id="purityDropBody" cx="38%" cy="34%" r="68%">
            <stop offset="0%" stopColor="#BFD6FF" stopOpacity="0.88" />
            <stop offset="32%" stopColor="#2F4BC0" stopOpacity="0.86" />
            <stop offset="74%" stopColor="#0B1B74" stopOpacity="0.95" />
            <stop offset="100%" stopColor="#050B2A" stopOpacity="0.98" />
          </radialGradient>
          <radialGradient id="purityDropCaustic" cx="56%" cy="78%" r="42%">
            <stop offset="0%" stopColor="#9DBBFF" stopOpacity="0.62" />
            <stop offset="100%" stopColor="#1B3FD0" stopOpacity="0" />
          </radialGradient>
          <linearGradient id="purityDropRim" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#F1F4FA" stopOpacity="0.72" />
            <stop offset="50%" stopColor="#9DBBFF" stopOpacity="0.20" />
            <stop offset="100%" stopColor="#BFD6FF" stopOpacity="0.50" />
          </linearGradient>
        </defs>
        <path
          d="M110 18C110 18 42 108 42 164C42 203.2 72.4 234 110 234C147.6 234 178 203.2 178 164C178 108 110 18 110 18Z"
          fill="url(#purityDropBody)"
          stroke="url(#purityDropRim)"
          strokeWidth="1.4"
        />
        <path
          d="M110 22C110 22 46 110 46 164C46 200.5 74.6 230 110 230C145.4 230 174 200.5 174 164C174 110 110 22 110 22Z"
          fill="url(#purityDropCaustic)"
        />
        <ellipse
          cx="82"
          cy="128"
          rx="11"
          ry="28"
          transform="rotate(-18 82 128)"
          fill="#F1F4FA"
          fillOpacity="0.68"
        />
        <circle cx="74" cy="166" r="4.5" fill="#BFD6FF" fillOpacity="0.52" />
      </svg>
    </div>
  );
}

/**
 * Interactive 3D raymarched water droplet with independent desktop and mobile
 * rendering/physics profiles, aspect-invariant min(w, h) projection, ResizeObserver
 * tracking, non-blocking touch interactions, and IntersectionObserver pausing.
 */
export default function DropletCanvas({
  reducedMotion = false,
  isMobile = false,
  onEmitRippleAtPoint,
  onStageBoundsChange,
  onDropletFrame,
}) {
  const stageRef = useRef(null);
  const canvasRef = useRef(null);
  const onDropletFrameRef = useRef(onDropletFrame);
  onDropletFrameRef.current = onDropletFrame;
  const [useFallback, setUseFallback] = useState(false);

  // Keep parent Hero informed of the droplet's real center position for ripple alignment
  useEffect(() => {
    const stage = stageRef.current;
    if (!stage || !onStageBoundsChange) return undefined;

    const notify = () => {
      const rect = stage.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        onStageBoundsChange(rect);
      }
    };

    notify();
    let ro = null;
    if (typeof ResizeObserver !== 'undefined') {
      ro = new ResizeObserver(notify);
      ro.observe(stage);
    }
    window.addEventListener('resize', notify, { passive: true });
    window.addEventListener('orientationchange', notify, { passive: true });
    return () => {
      if (ro) ro.disconnect();
      window.removeEventListener('resize', notify);
      window.removeEventListener('orientationchange', notify);
    };
  }, [onStageBoundsChange, isMobile]);

  useEffect(() => {
    if (reducedMotion) {
      setUseFallback(true);
      return undefined;
    }

    const canvas = canvasRef.current;
    const stage = stageRef.current;
    if (!canvas || !stage) return undefined;

    const cfg = isMobile ? DROPLET_CONFIG.mobile : DROPLET_CONFIG.desktop;

    let gl = null;
    try {
      gl = canvas.getContext('webgl2', {
        alpha: true,
        premultipliedAlpha: true,
        antialias: false,
        depth: false,
        stencil: false,
        powerPreference: isMobile ? 'default' : 'high-performance',
      });
    } catch {
      gl = null;
    }

    if (!gl) {
      setUseFallback(true);
      return undefined;
    }

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SHADER);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, DROPLET_RAYMARCH_FRAG);
    if (!vs || !fs) {
      if (vs) gl.deleteShader(vs);
      if (fs) gl.deleteShader(fs);
      setUseFallback(true);
      return undefined;
    }

    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);

    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      gl.deleteProgram(prog);
      setUseFallback(true);
      return undefined;
    }

    setUseFallback(false);

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW
    );
    const posLoc = gl.getAttribLocation(prog, 'a_position');
    if (posLoc >= 0) {
      gl.enableVertexAttribArray(posLoc);
      gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);
    }

    const uniforms = {
      resolution: gl.getUniformLocation(prog, 'u_resolution'),
      time: gl.getUniformLocation(prog, 'u_time'),
      offset: gl.getUniformLocation(prog, 'u_offset'),
      tilt: gl.getUniformLocation(prog, 'u_tilt'),
      modesA: gl.getUniformLocation(prog, 'u_modesA'),
      modesB: gl.getUniformLocation(prog, 'u_modesB'),
      ior: gl.getUniformLocation(prog, 'u_ior'),
      scale: gl.getUniformLocation(prog, 'u_scale'),
      dispersion: gl.getUniformLocation(prog, 'u_dispersion'),
      raymarchSteps: gl.getUniformLocation(prog, 'u_raymarchSteps'),
      chordSteps: gl.getUniformLocation(prog, 'u_chordSteps'),
      maxSatellites: gl.getUniformLocation(prog, 'u_maxSatellites'),
      satellites: gl.getUniformLocation(prog, 'u_satellites[0]'),
    };

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, cfg.maxDpr);
      const w = Math.max(1, Math.floor(rect.width * dpr));
      const h = Math.max(1, Math.floor(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
    };
    resize();

    let resizeObserver = null;
    if (typeof ResizeObserver !== 'undefined') {
      resizeObserver = new ResizeObserver(() => resize());
      resizeObserver.observe(stage);
    }
    window.addEventListener('resize', resize, { passive: true });
    window.addEventListener('orientationchange', resize, { passive: true });

    const phys = {
      posX: 0,
      posY: 0,
      velX: 0,
      velY: 0,
      targetX: 0,
      targetY: 0,
      modes: [0, 0, 0, 0, 0],
      modeVels: [0, 0, 0, 0, 0],
      satellites: Array.from({ length: 4 }, () => ({
        x: 0,
        y: 0,
        z: 0,
        vx: 0,
        vy: 0,
        r: 0,
        life: 0,
      })),
    };

    let lastPtr = null;
    let lastPtrTime = 0;
    let rippleCooldown = 0;

    const spawnSatellite = (dirX, dirY, speed) => {
      const activeCount = phys.satellites.filter((s) => s.life > 0.01).length;
      if (activeCount >= cfg.maxSatellites) return;
      const slot = phys.satellites.find((s) => s.life <= 0.01);
      if (!slot) return;
      const norm = Math.hypot(dirX, dirY) || 1;
      const nx = dirX / norm;
      const ny = dirY / norm;
      slot.x = phys.posX + nx * 0.24;
      slot.y = phys.posY + ny * 0.24;
      slot.z = 0.05;
      const launch = Math.min(0.75, 0.28 + speed * 0.12);
      slot.vx = nx * launch;
      slot.vy = ny * launch + 0.10;
      slot.r = 0.032 + Math.random() * 0.014;
      slot.life = 1.0;
    };

    const emitUnderDroplet = (strengthScale = 1.0) => {
      if (!onEmitRippleAtPoint) return;
      const rect = stage.getBoundingClientRect();
      onEmitRippleAtPoint(
        rect.left + rect.width * 0.5,
        rect.top + rect.height * 0.68,
        strengthScale
      );
    };

    const handleWindowPointerMove = (e) => {
      // On touch devices, avoid reacting to vertical page scrolling drags
      if (e.pointerType === 'touch') return;

      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const cx = rect.left + rect.width * 0.5;
      const cy = rect.top + rect.height * 0.5;
      const nx = (e.clientX - cx) / (rect.width * 0.5);
      const ny = -(e.clientY - cy) / (rect.height * 0.5);
      const dist = Math.hypot(nx, ny);

      if (dist < 2.1) {
        const falloff = Math.max(0, 1 - dist / 2.1);
        phys.targetX = Math.max(-cfg.maxOffset, Math.min(cfg.maxOffset, nx * 0.07 * falloff));
        phys.targetY = Math.max(-cfg.maxOffset, Math.min(cfg.maxOffset, ny * 0.07 * falloff));

        const now = performance.now();
        if (lastPtr && dist < 1.2) {
          const dt = Math.max(0.012, (now - lastPtrTime) * 0.001);
          const vx = (nx - lastPtr.x) / dt;
          const vy = (ny - lastPtr.y) / dt;
          const speed = Math.min(Math.hypot(vx, vy), 5.5);
          const prox = Math.max(0, 1 - dist / 1.2);

          if (speed > 0.22) {
            const gain = cfg.velocityExcitation * prox * 0.11;
            phys.modeVels[0] += (vx * 0.68 - vy * 0.36) * gain;
            phys.modeVels[1] += (vy * 0.68 + vx * 0.28) * gain;
            phys.modeVels[2] += -vx * 0.45 * gain;
            phys.modeVels[3] += vy * 0.45 * gain;
            phys.modeVels[4] += vy * 0.40 * gain;
          }

          if (speed > cfg.satelliteSpeedThreshold && dist < 0.72) {
            spawnSatellite(vx, vy, speed);
            if (now - rippleCooldown > 220) {
              rippleCooldown = now;
              emitUnderDroplet(0.6);
            }
          }
        }
        lastPtr = { x: nx, y: ny };
        lastPtrTime = now;
      } else {
        phys.targetX = 0;
        phys.targetY = 0;
        lastPtr = null;
      }
    };

    const handleStagePointerDown = (e) => {
      const isTouch = e.pointerType === 'touch';
      const impulse = cfg.clickExcitation * (isTouch ? 0.85 : 1.0);
      phys.modeVels[0] += (Math.random() - 0.5) * impulse * 6.5;
      phys.modeVels[2] += (Math.random() - 0.5) * impulse * 5.0;
      phys.modeVels[4] -= impulse * 4.4;
      phys.velY -= isTouch ? 0.18 : 0.25;
      if (!isTouch) {
        spawnSatellite(Math.random() - 0.5, 0.75, 2.0);
      }
      emitUnderDroplet(isTouch ? 0.75 : 1.0);
    };

    window.addEventListener('pointermove', handleWindowPointerMove, { passive: true });
    stage.addEventListener('pointerdown', handleStagePointerDown, { passive: true });

    let isVisible = true;
    let rafId = 0;
    const startTime = performance.now();
    let prevTime = startTime;
    let accumulator = 0;
    const satBuffer = new Float32Array(16);

    const stepPhysics = (dt, elapsedSec) => {
      const idleY =
        Math.sin(elapsedSec * Math.PI * 2 * cfg.idleBreathingHz) * cfg.idleFloatAmplitude;

      const ax = cfg.positionStiffness * (phys.targetX - phys.posX) - cfg.positionDamping * phys.velX;
      const ay =
        cfg.positionStiffness * (phys.targetY + idleY - phys.posY) - cfg.positionDamping * phys.velY;

      phys.velX += ax * dt;
      phys.velY += ay * dt;
      phys.posX += phys.velX * dt;
      phys.posY += phys.velY * dt;

      const modeFreqScale = [1.0, 1.04, 1.38, 1.42, 0.92];
      for (let i = 0; i < 5; i++) {
        const k = cfg.springStiffness * modeFreqScale[i];
        const c = cfg.springDamping;
        const acc = -k * phys.modes[i] - c * phys.modeVels[i];
        phys.modeVels[i] += acc * dt;
        phys.modes[i] = Math.max(-0.22, Math.min(0.22, phys.modes[i] + phys.modeVels[i] * dt));
      }

      for (let i = 0; i < 4; i++) {
        const s = phys.satellites[i];
        if (s.life > 0.001) {
          s.vx += (phys.posX - s.x) * 2.2 * dt;
          s.vy += ((phys.posY - s.y) * 2.2 - 0.55) * dt;
          s.vx *= 0.985;
          s.vy *= 0.985;
          s.x += s.vx * dt;
          s.y += s.vy * dt;
          s.life = Math.max(0, s.life - dt * 0.95);
        }
      }
    };

    const render = (now) => {
      if (!isVisible) {
        rafId = 0;
        return;
      }

      const frameDt = Math.min(0.05, Math.max(0, (now - prevTime) * 0.001));
      prevTime = now;
      const elapsed = (now - startTime) * 0.001;

      accumulator += frameDt;
      let steps = 0;
      while (accumulator >= cfg.fixedDt && steps < 6) {
        stepPhysics(cfg.fixedDt, elapsed);
        accumulator -= cfg.fixedDt;
        steps++;
      }

      for (let i = 0; i < 4; i++) {
        const s = phys.satellites[i];
        const activeRadius = s.life > 0.02 ? s.r * Math.sin(s.life * Math.PI * 0.5) : 0;
        satBuffer[i * 4 + 0] = s.x;
        satBuffer[i * 4 + 1] = s.y;
        satBuffer[i * 4 + 2] = s.z;
        satBuffer[i * 4 + 3] = activeRadius;
      }

      const idleBreath = Math.sin(elapsed * Math.PI * 2 * cfg.idleBreathingHz * 0.85) * 0.02;

      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(prog);
      gl.uniform2f(uniforms.resolution, canvas.width, canvas.height);
      gl.uniform1f(uniforms.time, elapsed);
      gl.uniform2f(uniforms.offset, phys.posX, phys.posY);
      gl.uniform2f(
        uniforms.tilt,
        Math.max(-0.48, Math.min(0.48, phys.velX * 1.0)),
        Math.max(-0.48, Math.min(0.48, phys.velY * 0.75))
      );
      gl.uniform4f(uniforms.modesA, phys.modes[0], phys.modes[1], phys.modes[2], phys.modes[3]);
      gl.uniform2f(uniforms.modesB, phys.modes[4] + idleBreath, 0.30 + Math.abs(phys.velX));
      gl.uniform1f(uniforms.ior, cfg.waterIOR);
      gl.uniform1f(uniforms.scale, cfg.dropletScale);
      gl.uniform1f(uniforms.dispersion, cfg.dispersion);
      gl.uniform1i(uniforms.raymarchSteps, cfg.raymarchSteps);
      gl.uniform1i(uniforms.chordSteps, cfg.chordSteps);
      gl.uniform1i(uniforms.maxSatellites, cfg.maxSatellites);
      gl.uniform4fv(uniforms.satellites, satBuffer);

      gl.bindVertexArray(vao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      if (onDropletFrameRef.current) {
        onDropletFrameRef.current(canvas, {
          posX: phys.posX,
          posY: phys.posY,
          velX: phys.velX,
          velY: phys.velY,
          breath: idleBreath,
          elapsed,
        });
      }

      rafId = requestAnimationFrame(render);
    };

    let observer = null;
    if (typeof IntersectionObserver !== 'undefined') {
      observer = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          if (!entry) return;
          isVisible = entry.isIntersecting;
          if (isVisible && !rafId) {
            prevTime = performance.now();
            rafId = requestAnimationFrame(render);
          } else if (!isVisible && rafId) {
            cancelAnimationFrame(rafId);
            rafId = 0;
          }
        },
        { threshold: 0.02 }
      );
      observer.observe(stage);
    }

    rafId = requestAnimationFrame(render);

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      if (observer) observer.disconnect();
      if (resizeObserver) resizeObserver.disconnect();
      window.removeEventListener('resize', resize);
      window.removeEventListener('orientationchange', resize);
      window.removeEventListener('pointermove', handleWindowPointerMove);
      stage.removeEventListener('pointerdown', handleStagePointerDown);
      gl.deleteBuffer(vbo);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(prog);
    };
  }, [reducedMotion, isMobile, onEmitRippleAtPoint]);

  return (
    <div
      ref={stageRef}
      className={`droplet-stage ${isMobile ? 'droplet-stage--mobile' : ''}`}
      role="img"
      aria-label="Interactive three-dimensional water droplet responding to pointer and touch motion"
    >
      {!useFallback ? (
        <canvas ref={canvasRef} className="droplet-webgl-canvas" />
      ) : (
        <StaticDropletFallback />
      )}

      <div className="droplet-rings" aria-hidden="true">
        <svg viewBox="0 0 320 84" preserveAspectRatio="xMidYMid meet">
          <ellipse
            className="droplet-ring-ellipse droplet-ring-ellipse--inner"
            cx="160"
            cy="42"
            rx="62"
            ry="13"
          />
          <ellipse
            className="droplet-ring-ellipse droplet-ring-ellipse--mid"
            cx="160"
            cy="42"
            rx="108"
            ry="22"
          />
          <ellipse
            className="droplet-ring-ellipse droplet-ring-ellipse--outer"
            cx="160"
            cy="42"
            rx="150"
            ry="31"
          />
        </svg>
      </div>
    </div>
  );
}
