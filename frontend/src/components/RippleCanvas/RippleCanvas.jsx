import React, { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { RIPPLE_CONFIG } from '../../config/physicsConstants';
import './RippleCanvas.css';

const QUAD_VERT_SHADER = `#version 300 es
precision highp float;
in vec2 a_position;
out vec2 v_uv;
void main() {
  v_uv = a_position * 0.5 + 0.5;
  gl_Position = vec4(a_position, 0.0, 1.0);
}
`;

const WAVE_STEP_FRAG_SHADER = `#version 300 es
precision highp float;

uniform sampler2D u_state;
uniform vec2 u_texel;
uniform vec2 u_aspectScale; // scales UV deltas so ripples are perfectly circular in pixel space
uniform float u_damping;
uniform float u_waveSpeedSq;
uniform vec4 u_drop;        // xy = uv, z = radius (normalized to min(w, h)), w = strength

in vec2 v_uv;
out vec4 outColor;

void main() {
  vec2 state = texture(u_state, v_uv).rg;
  float hCurr = state.r;
  float hPrev = state.g;

  // 9-point isotropic Laplacian for circular ripples without square grid artifacts
  float n  = texture(u_state, v_uv + vec2(0.0, u_texel.y)).r;
  float s  = texture(u_state, v_uv + vec2(0.0, -u_texel.y)).r;
  float e  = texture(u_state, v_uv + vec2(u_texel.x, 0.0)).r;
  float w  = texture(u_state, v_uv + vec2(-u_texel.x, 0.0)).r;
  float ne = texture(u_state, v_uv + vec2(u_texel.x, u_texel.y)).r;
  float nw = texture(u_state, v_uv + vec2(-u_texel.x, u_texel.y)).r;
  float se = texture(u_state, v_uv + vec2(u_texel.x, -u_texel.y)).r;
  float sw = texture(u_state, v_uv + vec2(-u_texel.x, -u_texel.y)).r;

  float laplacian = 0.20 * (n + s + e + w) + 0.05 * (ne + nw + se + sw) - hCurr;
  float hNext = (2.0 * hCurr - hPrev + (u_waveSpeedSq * 4.0) * laplacian) * u_damping;

  // Gentle absorbing sponge near boundaries
  vec2 edgeDist = min(v_uv, 1.0 - v_uv);
  float borderMask = smoothstep(0.0, 0.04, min(edgeDist.x, edgeDist.y));
  hNext *= mix(0.86, 1.0, borderMask);

  // Aspect-normalized Gaussian wave impulse
  if (abs(u_drop.w) > 0.0001 && u_drop.z > 0.0) {
    vec2 delta = (v_uv - u_drop.xy) * u_aspectScale;
    float r2 = dot(delta, delta) / max(u_drop.z * u_drop.z, 0.00001);
    float profile = (1.0 - 0.25 * r2) * exp(-r2);
    hNext += u_drop.w * profile;
  }

  hNext = clamp(hNext, -1.2, 1.2);
  outColor = vec4(hNext, hCurr, 0.0, 1.0);
}
`;

const DISPLAY_FRAG_SHADER = `#version 300 es
precision highp float;

uniform sampler2D u_state;
uniform vec2 u_texel;
uniform vec2 u_aspectScale;
uniform vec2 u_focalPoint; // Live UV position of the droplet stage
uniform float u_isMobile;
uniform float u_refraction;
uniform float u_specPower;
uniform float u_specIntensity;
uniform float u_crestIntensity;

in vec2 v_uv;
out vec4 outColor;

vec3 sampleHeroBackdrop(vec2 uv) {
  vec3 ink       = vec3(0.0196, 0.0431, 0.1647); // #050B2A
  vec3 deepBlue  = vec3(0.0431, 0.1059, 0.4549); // #0B1B74
  vec3 royalBlue = vec3(0.1059, 0.2471, 0.8157); // #1B3FD0
  vec3 skyTint   = vec3(0.6157, 0.7333, 1.0000); // #9DBBFF

  // Primary calm luminous pool aligned behind the droplet stage
  vec2 p1 = (uv - u_focalPoint) * u_aspectScale * (u_isMobile > 0.5 ? 0.95 : 0.76);
  float g1 = exp(-dot(p1, p1) * 2.15);

  // Subtle secondary upper-left marine depth
  vec2 p2 = (uv - vec2(0.16, 0.84)) * u_aspectScale * 0.62;
  float g2 = exp(-dot(p2, p2) * 3.4);

  vec3 col = mix(ink, deepBlue * 0.62, smoothstep(0.0, 0.95, uv.y));
  col = mix(col, deepBlue * 0.92, g2 * 0.52);
  col = mix(col, royalBlue * 0.82, g1 * 0.66);
  col += skyTint * pow(g1, 3.0) * 0.075;

  // Restrained architectural vignette
  vec2 vc = uv - 0.5;
  float vig = 1.0 - dot(vc, vc) * 0.36;
  return col * clamp(vig, 0.78, 1.0);
}

void main() {
  float hL = texture(u_state, v_uv - vec2(u_texel.x, 0.0)).r;
  float hR = texture(u_state, v_uv + vec2(u_texel.x, 0.0)).r;
  float hD = texture(u_state, v_uv - vec2(0.0, u_texel.y)).r;
  float hU = texture(u_state, v_uv + vec2(0.0, u_texel.y)).r;
  float hC = texture(u_state, v_uv).r;

  vec2 grad = vec2(hR - hL, hU - hD);
  vec3 normal = normalize(vec3(-grad.x * 2.5, -grad.y * 2.5, 1.0));

  // Protect text legibility differently on desktop (left column) vs mobile (upper stack)
  float textCalm = 1.0;
  if (u_isMobile > 0.5) {
    float upperText = smoothstep(0.42, 0.62, v_uv.y);
    textCalm = 1.0 - 0.58 * upperText;
  } else {
    float leftZone = 1.0 - smoothstep(0.12, 0.54, v_uv.x);
    float midY = smoothstep(0.16, 0.34, v_uv.y) * (1.0 - smoothstep(0.76, 0.92, v_uv.y));
    textCalm = 1.0 - 0.60 * (leftZone * midY);
  }

  vec2 refractedUv = clamp(v_uv + normal.xy * u_refraction * textCalm, 0.002, 0.998);
  vec3 baseCol = sampleHeroBackdrop(refractedUv);

  vec3 viewDir = vec3(0.0, 0.0, 1.0);
  vec3 lightDir = normalize(vec3(-0.32, 0.54, 0.78));
  vec3 halfVec = normalize(lightDir + viewDir);

  float spec = pow(max(dot(normal, halfVec), 0.0), u_specPower);
  float fresnel = pow(1.0 - max(dot(normal, viewDir), 0.0), 3.2);
  float crest = clamp(hC * 0.45 + length(grad) * 0.85, 0.0, 1.0);

  vec3 sky = vec3(0.6157, 0.7333, 1.0);
  vec3 pale = vec3(0.7490, 0.8392, 1.0);

  vec3 finalCol = baseCol;
  finalCol += sky * (crest * u_crestIntensity + fresnel * 0.10) * textCalm;
  finalCol += pale * spec * u_specIntensity * textCalm;

  outColor = vec4(finalCol, 1.0);
}
`;

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function createProgram(gl, vertSrc, fragSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragSrc);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  const prog = gl.createProgram();
  if (!prog) return null;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

function createPingPongTarget(gl, size) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, size, size, 0, gl.RGBA, gl.HALF_FLOAT, null);

  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);

  const complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  if (complete) {
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);

  if (!complete) {
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(tex);
    return null;
  }
  return { tex, fbo };
}

/**
 * GPU 2D wave-equation background simulation with independent desktop and
 * mobile rendering configurations, ResizeObserver synchronization,
 * non-blocking touch support, and IntersectionObserver off-screen pausing.
 */
const RippleCanvas = forwardRef(function RippleCanvas(
  { reducedMotion = false, isMobile = false, heroRef, focalPointRef, onRippleEmit },
  ref
) {
  const canvasRef = useRef(null);
  const queueRef = useRef([]);
  const onRippleEmitRef = useRef(onRippleEmit);
  onRippleEmitRef.current = onRippleEmit;
  const [fallbackMode, setFallbackMode] = useState(false);

  const activeConfig = isMobile ? RIPPLE_CONFIG.mobile : RIPPLE_CONFIG.desktop;

  const enqueueDrop = (drop) => {
    if (queueRef.current.length < 8) {
      queueRef.current.push(drop);
      onRippleEmitRef.current?.({
        x: drop.x,
        y: drop.y,
        radius: drop.radius,
        strength: drop.strength,
        time: performance.now(),
      });
    }
  };

  useImperativeHandle(
    ref,
    () => ({
      addDropAtUv(uvX, uvY, radius, strength) {
        if (reducedMotion) return;
        enqueueDrop({
          x: uvX,
          y: uvY,
          radius: radius ?? activeConfig.pointerRadius,
          strength: strength ?? -activeConfig.clickImpulse * 0.65,
        });
      },
      addDropAtClientPoint(clientX, clientY, radius, strength) {
        if (reducedMotion) return;
        const canvas = canvasRef.current;
        if (!canvas) return;
        const rect = canvas.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const uvX = (clientX - rect.left) / rect.width;
        const uvY = 1.0 - (clientY - rect.top) / rect.height;
        if (uvX < 0 || uvX > 1 || uvY < 0 || uvY > 1) return;
        enqueueDrop({
          x: uvX,
          y: uvY,
          radius: radius ?? activeConfig.clickRadius,
          strength: strength ?? -activeConfig.clickImpulse * 0.7,
        });
      },
    }),
    [reducedMotion, activeConfig]
  );

  useEffect(() => {
    if (reducedMotion) {
      setFallbackMode(true);
      return undefined;
    }

    const canvas = canvasRef.current;
    if (!canvas) return undefined;

    let gl = null;
    try {
      gl = canvas.getContext('webgl2', {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        powerPreference: isMobile ? 'default' : 'high-performance',
      });
    } catch {
      gl = null;
    }

    if (!gl) {
      setFallbackMode(true);
      return undefined;
    }

    const floatExt = gl.getExtension('EXT_color_buffer_float');
    if (!floatExt) {
      setFallbackMode(true);
      return undefined;
    }

    const cfg = isMobile ? RIPPLE_CONFIG.mobile : RIPPLE_CONFIG.desktop;
    const simSize = cfg.resolution;

    const targetA = createPingPongTarget(gl, simSize);
    const targetB = createPingPongTarget(gl, simSize);
    const stepProg = createProgram(gl, QUAD_VERT_SHADER, WAVE_STEP_FRAG_SHADER);
    const dispProg = createProgram(gl, QUAD_VERT_SHADER, DISPLAY_FRAG_SHADER);

    if (!targetA || !targetB || !stepProg || !dispProg) {
      if (targetA) {
        gl.deleteFramebuffer(targetA.fbo);
        gl.deleteTexture(targetA.tex);
      }
      if (targetB) {
        gl.deleteFramebuffer(targetB.fbo);
        gl.deleteTexture(targetB.tex);
      }
      if (stepProg) gl.deleteProgram(stepProg);
      if (dispProg) gl.deleteProgram(dispProg);
      setFallbackMode(true);
      return undefined;
    }

    setFallbackMode(false);

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW
    );

    const bindPosAttr = (prog) => {
      const loc = gl.getAttribLocation(prog, 'a_position');
      if (loc >= 0) {
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      }
    };
    bindPosAttr(stepProg);
    bindPosAttr(dispProg);

    const stepUniforms = {
      state: gl.getUniformLocation(stepProg, 'u_state'),
      texel: gl.getUniformLocation(stepProg, 'u_texel'),
      aspectScale: gl.getUniformLocation(stepProg, 'u_aspectScale'),
      damping: gl.getUniformLocation(stepProg, 'u_damping'),
      waveSpeedSq: gl.getUniformLocation(stepProg, 'u_waveSpeedSq'),
      drop: gl.getUniformLocation(stepProg, 'u_drop'),
    };

    const dispUniforms = {
      state: gl.getUniformLocation(dispProg, 'u_state'),
      texel: gl.getUniformLocation(dispProg, 'u_texel'),
      aspectScale: gl.getUniformLocation(dispProg, 'u_aspectScale'),
      focalPoint: gl.getUniformLocation(dispProg, 'u_focalPoint'),
      isMobile: gl.getUniformLocation(dispProg, 'u_isMobile'),
      refraction: gl.getUniformLocation(dispProg, 'u_refraction'),
      specPower: gl.getUniformLocation(dispProg, 'u_specPower'),
      specIntensity: gl.getUniformLocation(dispProg, 'u_specIntensity'),
      crestIntensity: gl.getUniformLocation(dispProg, 'u_crestIntensity'),
    };

    let readTarget = targetA;
    let writeTarget = targetB;
    let scaleX = 1.6;
    let scaleY = 1.0;
    let isVisible = true;
    let rafId = 0;

    const getFocalUv = () => {
      if (focalPointRef?.current) {
        return focalPointRef.current;
      }
      return isMobile ? { x: 0.5, y: 0.28 } : { x: 0.72, y: 0.50 };
    };

    const resizeCanvas = () => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, cfg.maxDpr);
      const width = Math.max(1, Math.floor(rect.width * dpr));
      const height = Math.max(1, Math.floor(rect.height * dpr));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      // Normalize distances against min(width, height) so circles stay true in both landscape and portrait
      const minDim = Math.min(rect.width, rect.height);
      scaleX = rect.width / minDim;
      scaleY = rect.height / minDim;
    };

    resizeCanvas();

    const hostEl = heroRef?.current || canvas.parentElement;
    let resizeObserver = null;
    if (typeof ResizeObserver !== 'undefined' && hostEl) {
      resizeObserver = new ResizeObserver(() => resizeCanvas());
      resizeObserver.observe(hostEl);
    }
    window.addEventListener('resize', resizeCanvas, { passive: true });
    window.addEventListener('orientationchange', resizeCanvas, { passive: true });

    let lastPointer = null;
    let lastMoveTime = 0;

    const toUv = (clientX, clientY) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const x = (clientX - rect.left) / rect.width;
      const y = 1.0 - (clientY - rect.top) / rect.height;
      if (x < 0 || x > 1 || y < 0 || y > 1) return null;
      return { x, y };
    };

    const handlePointerMove = (e) => {
      const uv = toUv(e.clientX, e.clientY);
      if (!uv) {
        lastPointer = null;
        return;
      }
      const isTouch = e.pointerType === 'touch';
      const now = performance.now();
      const throttleMs = isTouch ? 36 : 14;

      if (lastPointer && now - lastMoveTime >= throttleMs) {
        const dx = (uv.x - lastPointer.x) * scaleX;
        const dy = (uv.y - lastPointer.y) * scaleY;
        const dist = Math.hypot(dx, dy);
        const dt = Math.max(0.014, (now - lastMoveTime) * 0.001);
        const speed = Math.min(dist / dt, isTouch ? 1.8 : 3.2);

        if (dist > 0.004 && queueRef.current.length < 8) {
          const strengthFactor = isTouch ? cfg.pointerStrength * 0.65 : cfg.pointerStrength;
          const impulse = Math.min(isTouch ? 0.22 : 0.36, 0.045 + speed * strengthFactor * 0.24);
          const drop = {
            x: uv.x,
            y: uv.y,
            radius: cfg.pointerRadius,
            strength: -impulse,
          };
          queueRef.current.push(drop);
          onRippleEmitRef.current?.({ ...drop, time: now });
          lastPointer = uv;
          lastMoveTime = now;
        }
      } else if (!lastPointer) {
        lastPointer = uv;
        lastMoveTime = now;
      }
    };

    const handlePointerDown = (e) => {
      const uv = toUv(e.clientX, e.clientY);
      if (!uv) return;
      const now = performance.now();
      lastPointer = uv;
      lastMoveTime = now;
      const isTouch = e.pointerType === 'touch';
      const drop = {
        x: uv.x,
        y: uv.y,
        radius: cfg.clickRadius,
        strength: -(isTouch ? cfg.clickImpulse * 0.72 : cfg.clickImpulse),
      };
      queueRef.current.push(drop);
      onRippleEmitRef.current?.({ ...drop, time: now });
    };

    const handlePointerUpOrLeave = () => {
      lastPointer = null;
    };

    // Passive listeners only — never interfere with native touch scrolling
    if (hostEl) {
      hostEl.addEventListener('pointermove', handlePointerMove, { passive: true });
      hostEl.addEventListener('pointerdown', handlePointerDown, { passive: true });
      hostEl.addEventListener('pointerup', handlePointerUpOrLeave, { passive: true });
      hostEl.addEventListener('pointercancel', handlePointerUpOrLeave, { passive: true });
      hostEl.addEventListener('pointerleave', handlePointerUpOrLeave, { passive: true });
    }

    // Gentle initial ripple right under the droplet stage
    const initialFocal = getFocalUv();
    const initialDrop = {
      x: initialFocal.x,
      y: initialFocal.y,
      radius: cfg.clickRadius,
      strength: -0.26,
    };
    queueRef.current.push(initialDrop);
    onRippleEmitRef.current?.({ ...initialDrop, time: performance.now() });

    let lastAmbientTime = performance.now();

    const stepSimulation = (drop) => {
      gl.useProgram(stepProg);
      gl.bindFramebuffer(gl.FRAMEBUFFER, writeTarget.fbo);
      gl.viewport(0, 0, simSize, simSize);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, readTarget.tex);
      gl.uniform1i(stepUniforms.state, 0);
      gl.uniform2f(stepUniforms.texel, 1 / simSize, 1 / simSize);
      gl.uniform2f(stepUniforms.aspectScale, scaleX, scaleY);
      gl.uniform1f(stepUniforms.damping, cfg.damping);
      gl.uniform1f(stepUniforms.waveSpeedSq, cfg.waveSpeedSq);

      if (drop) {
        gl.uniform4f(stepUniforms.drop, drop.x, drop.y, drop.radius, drop.strength);
      } else {
        gl.uniform4f(stepUniforms.drop, 0, 0, 0, 0);
      }

      gl.bindVertexArray(vao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      const temp = readTarget;
      readTarget = writeTarget;
      writeTarget = temp;
    };

    const renderFrame = (now) => {
      if (!isVisible) {
        rafId = 0;
        return;
      }

      const focal = getFocalUv();
      if (now - lastAmbientTime > cfg.ambientDropInterval * 1000) {
        lastAmbientTime = now;
        if (queueRef.current.length === 0) {
          const ambientDrop = {
            x: focal.x + (Math.random() - 0.5) * 0.03,
            y: focal.y + (Math.random() - 0.5) * 0.03,
            radius: cfg.pointerRadius * 1.35,
            strength: -0.14,
          };
          queueRef.current.push(ambientDrop);
          onRippleEmitRef.current?.({ ...ambientDrop, time: now });
        }
      }

      for (let s = 0; s < cfg.simSubsteps; s++) {
        stepSimulation(queueRef.current.shift() || null);
      }

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(dispProg);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, readTarget.tex);
      gl.uniform1i(dispUniforms.state, 0);
      gl.uniform2f(dispUniforms.texel, 1 / simSize, 1 / simSize);
      gl.uniform2f(dispUniforms.aspectScale, scaleX, scaleY);
      gl.uniform2f(dispUniforms.focalPoint, focal.x, focal.y);
      gl.uniform1f(dispUniforms.isMobile, isMobile ? 1.0 : 0.0);
      gl.uniform1f(dispUniforms.refraction, cfg.refractionStrength);
      gl.uniform1f(dispUniforms.specPower, cfg.specularPower);
      gl.uniform1f(dispUniforms.specIntensity, cfg.specularIntensity);
      gl.uniform1f(dispUniforms.crestIntensity, cfg.crestTintIntensity);

      gl.bindVertexArray(vao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      rafId = requestAnimationFrame(renderFrame);
    };

    const observerTarget = hostEl || canvas;
    let observer = null;
    if (typeof IntersectionObserver !== 'undefined') {
      observer = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          if (!entry) return;
          isVisible = entry.isIntersecting;
          if (isVisible && !rafId) {
            lastAmbientTime = performance.now();
            rafId = requestAnimationFrame(renderFrame);
          } else if (!isVisible && rafId) {
            cancelAnimationFrame(rafId);
            rafId = 0;
          }
        },
        { threshold: 0.02 }
      );
      observer.observe(observerTarget);
    }

    rafId = requestAnimationFrame(renderFrame);

    return () => {
      if (rafId) cancelAnimationFrame(rafId);
      if (observer) observer.disconnect();
      if (resizeObserver) resizeObserver.disconnect();
      window.removeEventListener('resize', resizeCanvas);
      window.removeEventListener('orientationchange', resizeCanvas);
      if (hostEl) {
        hostEl.removeEventListener('pointermove', handlePointerMove);
        hostEl.removeEventListener('pointerdown', handlePointerDown);
        hostEl.removeEventListener('pointerup', handlePointerUpOrLeave);
        hostEl.removeEventListener('pointercancel', handlePointerUpOrLeave);
        hostEl.removeEventListener('pointerleave', handlePointerUpOrLeave);
      }
      gl.deleteBuffer(vbo);
      gl.deleteVertexArray(vao);
      gl.deleteFramebuffer(targetA.fbo);
      gl.deleteTexture(targetA.tex);
      gl.deleteFramebuffer(targetB.fbo);
      gl.deleteTexture(targetB.tex);
      gl.deleteProgram(stepProg);
      gl.deleteProgram(dispProg);
    };
  }, [reducedMotion, isMobile, heroRef, focalPointRef]);

  return (
    <div className="ripple-canvas-wrapper" aria-hidden="true">
      {!fallbackMode ? (
        <canvas ref={canvasRef} className="ripple-canvas" />
      ) : (
        <div className="ripple-static-overlay" />
      )}
    </div>
  );
});

export default RippleCanvas;
