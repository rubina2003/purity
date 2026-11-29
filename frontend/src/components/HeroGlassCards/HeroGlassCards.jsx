import React, {
  forwardRef,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react';
import { DROPLET_CONFIG } from '../../config/physicsConstants';
import './HeroGlassCards.css';

// Matches RippleCanvas desktop 9-point isotropic Laplacian wave speed (~0.118 UV/sec)
const WAVE_SPEED_UV = 0.118;
const MAX_ACTIVE_RIPPLES = 12;

/**
 * Fallback static teardrop silhouette used only under prefers-reduced-motion
 * or when WebGL2 is unavailable, ensuring the glass cards still carry a
 * subtle mirrored reflection of the teardrop.
 */
function StaticReflectionSvg({ variant }) {
  const gradId = `heroCardDropGrad-${variant}`;
  const causticId = `heroCardDropCaustic-${variant}`;
  return (
    <svg
      className={`hero-glass-reflection-fallback hero-glass-reflection-fallback--${variant}`}
      viewBox="0 0 220 260"
      fill="none"
      aria-hidden="true"
    >
      <defs>
        <radialGradient id={gradId} cx="38%" cy="34%" r="68%">
          <stop offset="0%" stopColor="#BFD6FF" stopOpacity="0.82" />
          <stop offset="35%" stopColor="#2F4BC0" stopOpacity="0.62" />
          <stop offset="76%" stopColor="#0B1B74" stopOpacity="0.45" />
          <stop offset="100%" stopColor="#050B2A" stopOpacity="0" />
        </radialGradient>
        <radialGradient id={causticId} cx="56%" cy="76%" r="44%">
          <stop offset="0%" stopColor="#9DBBFF" stopOpacity="0.58" />
          <stop offset="100%" stopColor="#1B3FD0" stopOpacity="0" />
        </radialGradient>
      </defs>
      <path
        d="M110 18C110 18 42 108 42 164C42 203.2 72.4 234 110 234C147.6 234 178 203.2 178 164C178 108 110 18 110 18Z"
        fill={`url(#${gradId})`}
        stroke="#BFD6FF"
        strokeOpacity="0.34"
        strokeWidth="1.4"
      />
      <path
        d="M110 22C110 22 46 110 46 164C46 200.5 74.6 230 110 230C145.4 230 174 200.5 174 164C174 110 110 22 110 22Z"
        fill={`url(#${causticId})`}
      />
      <ellipse
        cx="82"
        cy="128"
        rx="11"
        ry="28"
        transform="rotate(-18 82 128)"
        fill="#F4F7FF"
        fillOpacity="0.62"
      />
    </svg>
  );
}

/**
 * Desktop-only empty glassmorphic cards floating around the hero water droplet.
 * - Top-left and mid-right placement framing the droplet stage
 * - Coupled directly to RippleCanvas emissions so each card buoyantly rides
 *   and shimmers along expanding concentric ripple fronts
 * - Renders a live mirrored optical reflection of the actual WebGL teardrop
 *   inside each glass pane with Fresnel edge falloff and parallax
 */
const HeroGlassCards = forwardRef(function HeroGlassCards(
  { heroRef, reducedMotion = false },
  ref
) {
  const topLeftCardRef = useRef(null);
  const midRightCardRef = useRef(null);
  const topLeftCanvasRef = useRef(null);
  const midRightCanvasRef = useRef(null);
  const [hasLiveFrames, setHasLiveFrames] = useState(false);
  const hasLiveFramesRef = useRef(false);

  // Cached hero-relative UV coordinates for each card (updated on resize, never per-frame)
  const cardUvsRef = useRef({
    topLeft: { x: 0.60, y: 0.72 },
    midRight: { x: 0.86, y: 0.48 },
  });

  // Fixed-size pool of active traveling wave pulses emitted by RippleCanvas
  const ripplesRef = useRef([]);

  // Smoothed per-card physical state so wave responses stay silky
  const smoothStateRef = useRef({
    topLeft: { h: 0, gx: 0, gy: 0, crest: 0, sweep: 0.15 },
    midRight: { h: 0, gx: 0, gy: 0, crest: 0, sweep: 0.15 },
  });

  useEffect(() => {
    const updateCardUvs = () => {
      const hero = heroRef?.current;
      if (!hero) return;
      const heroRect = hero.getBoundingClientRect();
      if (heroRect.width <= 0 || heroRect.height <= 0) return;

      const measure = (el, fallback) => {
        if (!el) return fallback;
        const r = el.getBoundingClientRect();
        if (r.width <= 0 || r.height <= 0) return fallback;
        return {
          x: (r.left + r.width * 0.5 - heroRect.left) / heroRect.width,
          y: 1.0 - (r.top + r.height * 0.5 - heroRect.top) / heroRect.height,
        };
      };

      cardUvsRef.current = {
        topLeft: measure(topLeftCardRef.current, cardUvsRef.current.topLeft),
        midRight: measure(midRightCardRef.current, cardUvsRef.current.midRight),
      };
    };

    const raf = requestAnimationFrame(updateCardUvs);
    let ro = null;
    if (typeof ResizeObserver !== 'undefined' && heroRef?.current) {
      ro = new ResizeObserver(updateCardUvs);
      ro.observe(heroRef.current);
    }
    window.addEventListener('resize', updateCardUvs, { passive: true });
    return () => {
      cancelAnimationFrame(raf);
      if (ro) ro.disconnect();
      window.removeEventListener('resize', updateCardUvs);
    };
  }, [heroRef]);

  useImperativeHandle(
    ref,
    () => ({
      pushRipple(ripple) {
        if (reducedMotion || !ripple) return;
        const pool = ripplesRef.current;
        pool.push({
          x: ripple.x,
          y: ripple.y,
          strength: Math.min(0.65, Math.abs(ripple.strength || 0.2)),
          radius: ripple.radius || 0.04,
          time: ripple.time || performance.now(),
        });
        if (pool.length > MAX_ACTIVE_RIPPLES) {
          pool.shift();
        }
      },

      renderDropletFrame(sourceCanvas, dropletState) {
        if (reducedMotion || !sourceCanvas || sourceCanvas.width <= 0) return;

        if (!hasLiveFramesRef.current) {
          hasLiveFramesRef.current = true;
          setHasLiveFrames(true);
        }

        const now = performance.now();
        const ripples = ripplesRef.current;

        // Prune expired wave packets (> 5.2s old)
        while (ripples.length > 0 && now - ripples[0].time > 5200) {
          ripples.shift();
        }

        const sampleWaveAt = (uv) => {
          let h = 0;
          let gx = 0;
          let gy = 0;
          let crest = 0;
          let leadProgress = 0;

          for (let i = 0; i < ripples.length; i++) {
            const rp = ripples[i];
            const ageSec = (now - rp.time) * 0.001;
            if (ageSec < 0 || ageSec > 5.0) continue;

            const dx = uv.x - rp.x;
            const dy = uv.y - rp.y;
            const dist = Math.hypot(dx, dy) || 0.0001;
            const front = WAVE_SPEED_UV * ageSec;
            const delta = dist - front;

            // Smooth expanding radial wave packet
            const packetWidth = 0.068 + ageSec * 0.012;
            const env = Math.exp(-(delta * delta) / (2 * packetWidth * packetWidth));
            const decay = Math.exp(-ageSec * 0.72) / (1 + dist * 2.4);
            const amp = rp.strength * env * decay;

            if (amp > 0.0015) {
              const phase = delta * 34.0;
              const waveVal = Math.cos(phase) * amp;
              const slopeVal = -Math.sin(phase) * amp * 1.45;
              const dirX = dx / dist;
              const dirY = dy / dist;

              h += waveVal;
              gx += slopeVal * dirX;
              gy += slopeVal * dirY;
              crest = Math.min(1.0, crest + env * decay * rp.strength * 4.4);

              // Track wave sweep across the card (0 = entering facing edge, 1 = leaving outer edge)
              const localSweep = Math.max(0, Math.min(1, 0.5 - delta / (packetWidth * 2.2)));
              if (env > 0.25) {
                leadProgress = Math.max(leadProgress, localSweep);
              }
            }
          }

          return { h, gx, gy, crest, leadProgress };
        };

        const elapsed = dropletState.elapsed || 0;
        const cfg = DROPLET_CONFIG.desktop;
        const baseFreq = Math.PI * 2 * cfg.idleBreathingHz;

        const updateCard = (key, cardEl, canvasEl, config) => {
          if (!cardEl) return;
          const uv = cardUvsRef.current[key];
          const raw = sampleWaveAt(uv);
          const sm = smoothStateRef.current[key];

          // Exponential smoothing for buttery liquid buoyancy
          const alpha = 0.16;
          sm.h += (raw.h - sm.h) * alpha;
          sm.gx += (raw.gx - sm.gx) * alpha;
          sm.gy += (raw.gy - sm.gy) * alpha;
          sm.crest += (raw.crest - sm.crest) * 0.14;
          const targetSweep = raw.crest > 0.04 ? raw.leadProgress : (elapsed * 0.19 + config.phaseOffset) % 1;
          sm.sweep += (targetSweep - sm.sweep) * 0.12;

          // Subtle concentric ambient ripple breathing phase-lagged radially from the droplet
          const ambientRing = Math.sin(elapsed * 1.21 - config.radialLag);
          const breathWave = Math.sin(elapsed * baseFreq - config.radialLag * 0.65);

          // Coupled physical translation & 3D tilt following the wave normal
          const floatY = breathWave * 2.6 + ambientRing * 1.4 - sm.h * 26.0;
          const floatX = Math.cos(elapsed * 0.92 - config.radialLag) * 1.1 + sm.gx * 12.0;
          const floatZ = sm.crest * 10.0 + ambientRing * 2.5;
          const rotX = config.baseRotX + sm.gy * 18.0 + ambientRing * 1.1;
          const rotY = config.baseRotY - sm.gx * 20.0 + breathWave * 1.2;
          const rotZ = config.baseRotZ + sm.gx * 2.2;
          const scale = 1.0 + sm.crest * 0.018 + ambientRing * 0.005;

          cardEl.style.transform =
            `translate3d(${floatX.toFixed(2)}px, ${floatY.toFixed(2)}px, ${floatZ.toFixed(2)}px) ` +
            `rotateX(${rotX.toFixed(2)}deg) rotateY(${rotY.toFixed(2)}deg) rotateZ(${rotZ.toFixed(2)}deg) ` +
            `scale(${scale.toFixed(4)})`;

          // Proximity brightening when droplet sways toward this card
          const prox = Math.max(
            0,
            Math.min(1, 0.5 + (dropletState.posX * config.proxDirX + dropletState.posY * config.proxDirY) * 4.5)
          );
          const totalGlow = Math.min(1, 0.22 + sm.crest * 0.72 + prox * 0.22 + (ambientRing * 0.5 + 0.5) * 0.14);

          cardEl.style.setProperty('--ripple-crest', sm.crest.toFixed(3));
          cardEl.style.setProperty('--ripple-sweep', `${(sm.sweep * 100).toFixed(1)}%`);
          cardEl.style.setProperty('--droplet-glow', totalGlow.toFixed(3));

          // Draw live mirrored teardrop reflection directly from the WebGL droplet framebuffer
          if (!canvasEl) return;
          const ctx = canvasEl.getContext('2d');
          if (!ctx) return;

          const cw = canvasEl.width;
          const ch = canvasEl.height;
          ctx.clearRect(0, 0, cw, ch);

          const aspect = sourceCanvas.height / Math.max(1, sourceCanvas.width);
          const drawW = cw * config.reflScale;
          const drawH = drawW * aspect;

          // Optical mirror parallax + gentle ripple surface refraction shift
          const px = dropletState.posX * config.parallaxX - sm.gx * 16.0;
          const py = -dropletState.posY * config.parallaxY + sm.gy * 14.0;
          const tiltAngle =
            config.reflAngle + dropletState.velX * 0.07 + sm.gx * 0.10;

          ctx.save();
          ctx.translate(cw * config.reflAnchorX + px, ch * config.reflAnchorY + py);
          ctx.rotate(tiltAngle);
          ctx.scale(config.reflScaleX, config.reflScaleY);

          // Soft wide caustic bounce behind the crisp mirror silhouette
          ctx.globalAlpha = 0.24 + sm.crest * 0.14 + prox * 0.08;
          ctx.drawImage(
            sourceCanvas,
            -drawW * 0.53,
            -drawH * 0.53,
            drawW * 1.06,
            drawH * 1.06
          );

          // Primary mirrored reflection of the live 3D raymarched teardrop
          ctx.globalAlpha = Math.min(0.96, 0.76 + sm.crest * 0.15 + prox * 0.10);
          ctx.drawImage(sourceCanvas, -drawW * 0.5, -drawH * 0.5, drawW, drawH);
          ctx.restore();
        };

        updateCard('topLeft', topLeftCardRef.current, topLeftCanvasRef.current, {
          baseRotX: 5.0,
          baseRotY: 8.0,
          baseRotZ: -2.0,
          radialLag: 1.25,
          phaseOffset: 0.15,
          proxDirX: -1,
          proxDirY: 1,
          reflScale: 1.18,
          reflAnchorX: 0.72,
          reflAnchorY: 0.62,
          reflAngle: -0.24,
          reflScaleX: -1.02,
          reflScaleY: 0.94,
          parallaxX: 44,
          parallaxY: 34,
        });

        updateCard('midRight', midRightCardRef.current, midRightCanvasRef.current, {
          baseRotX: -2.5,
          baseRotY: -10.0,
          baseRotZ: 1.6,
          radialLag: 0.65,
          phaseOffset: 0.58,
          proxDirX: 1,
          proxDirY: -0.25,
          reflScale: 1.26,
          reflAnchorX: 0.20,
          reflAnchorY: 0.52,
          reflAngle: 0.12,
          reflScaleX: -1.04,
          reflScaleY: 0.98,
          parallaxX: 46,
          parallaxY: 34,
        });
      },
    }),
    [reducedMotion]
  );

  return (
    <div className="hero-glass-cards" aria-hidden="true">
      {/* Top-Left Empty Glassmorphic Card */}
      <div
        ref={topLeftCardRef}
        className="hero-glass-card hero-glass-card--top-left"
      >
        <div className="hero-glass-caustic-bounce hero-glass-caustic-bounce--top-left" />

        <div className="hero-glass-reflection-wrap hero-glass-reflection-wrap--top-left">
          {!reducedMotion && (
            <canvas
              ref={topLeftCanvasRef}
              className="hero-glass-reflection-canvas"
              width={240}
              height={156}
            />
          )}
          {(reducedMotion || !hasLiveFrames) && (
            <StaticReflectionSvg variant="top-left" />
          )}
        </div>

        {/* Concentric ripple arcs centered toward the droplet (bottom-right) */}
        <svg
          className="hero-glass-ripple-arcs hero-glass-ripple-arcs--top-left"
          viewBox="0 0 140 90"
          preserveAspectRatio="none"
        >
          <circle className="hero-glass-arc hero-glass-arc--1" cx="152" cy="108" r="54" />
          <circle className="hero-glass-arc hero-glass-arc--2" cx="152" cy="108" r="88" />
          <circle className="hero-glass-arc hero-glass-arc--3" cx="152" cy="108" r="124" />
        </svg>

        <div className="hero-glass-ripple-sheen hero-glass-ripple-sheen--top-left" />
        <div className="hero-glass-rim-highlight hero-glass-rim-highlight--top-left" />
      </div>

      {/* Mid-Right Empty Glassmorphic Card */}
      <div
        ref={midRightCardRef}
        className="hero-glass-card hero-glass-card--mid-right"
      >
        <div className="hero-glass-caustic-bounce hero-glass-caustic-bounce--mid-right" />

        <div className="hero-glass-reflection-wrap hero-glass-reflection-wrap--mid-right">
          {!reducedMotion && (
            <canvas
              ref={midRightCanvasRef}
              className="hero-glass-reflection-canvas"
              width={252}
              height={164}
            />
          )}
          {(reducedMotion || !hasLiveFrames) && (
            <StaticReflectionSvg variant="mid-right" />
          )}
        </div>

        {/* Concentric ripple arcs centered toward the droplet (mid-left) */}
        <svg
          className="hero-glass-ripple-arcs hero-glass-ripple-arcs--mid-right"
          viewBox="0 0 148 96"
          preserveAspectRatio="none"
        >
          <circle className="hero-glass-arc hero-glass-arc--1" cx="-22" cy="52" r="52" />
          <circle className="hero-glass-arc hero-glass-arc--2" cx="-22" cy="52" r="86" />
          <circle className="hero-glass-arc hero-glass-arc--3" cx="-22" cy="52" r="122" />
        </svg>

        <div className="hero-glass-ripple-sheen hero-glass-ripple-sheen--mid-right" />
        <div className="hero-glass-rim-highlight hero-glass-rim-highlight--mid-right" />
      </div>
    </div>
  );
});

export default HeroGlassCards;
