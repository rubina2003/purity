import React, { useCallback, useRef } from 'react';
import { Link } from 'react-router-dom';
import RippleCanvas from '../RippleCanvas/RippleCanvas';
import DropletCanvas from '../DropletCanvas/DropletCanvas';
import HeroGlassCards from '../HeroGlassCards/HeroGlassCards';
import { RIPPLE_CONFIG } from '../../config/physicsConstants';
import { triggerWaterRipple } from '../../utils/waterRipple';
import './Hero.css';

export default function Hero({ reducedMotion, isMobile }) {
  const heroRef = useRef(null);
  const rippleRef = useRef(null);
  const glassCardsRef = useRef(null);
  const focalPointRef = useRef(isMobile ? { x: 0.5, y: 0.28 } : { x: 0.72, y: 0.5 });

  const handleStageBoundsChange = useCallback((stageRect) => {
    const hero = heroRef.current;
    if (!hero) return;
    const heroRect = hero.getBoundingClientRect();
    if (heroRect.width <= 0 || heroRect.height <= 0) return;

    const uvX = (stageRect.left + stageRect.width * 0.5 - heroRect.left) / heroRect.width;
    const uvY = 1.0 - (stageRect.top + stageRect.height * 0.5 - heroRect.top) / heroRect.height;

    if (Number.isFinite(uvX) && Number.isFinite(uvY)) {
      focalPointRef.current = {
        x: Math.max(0.15, Math.min(0.85, uvX)),
        y: Math.max(0.12, Math.min(0.85, uvY)),
      };
    }
  }, []);

  const handleEmitRippleAtPoint = useCallback(
    (clientX, clientY, strengthScale = 1.0) => {
      const cfg = isMobile ? RIPPLE_CONFIG.mobile : RIPPLE_CONFIG.desktop;
      rippleRef.current?.addDropAtClientPoint(
        clientX,
        clientY,
        cfg.clickRadius,
        -cfg.clickImpulse * 0.85 * strengthScale
      );
    },
    [isMobile]
  );

  const handleRippleEmit = useCallback((ripple) => {
    glassCardsRef.current?.pushRipple(ripple);
  }, []);

  const handleDropletFrame = useCallback((canvas, dropletState) => {
    glassCardsRef.current?.renderDropletFrame(canvas, dropletState);
  }, []);

  return (
    <section
      ref={heroRef}
      className="hero-section dark-surface"
      aria-labelledby="hero-heading"
    >
      <RippleCanvas
        ref={rippleRef}
        heroRef={heroRef}
        focalPointRef={focalPointRef}
        reducedMotion={reducedMotion}
        isMobile={isMobile}
        onRippleEmit={!isMobile ? handleRippleEmit : undefined}
      />

      <div className="container hero-inner">
        <div className="hero-copy">
          <span className="mono-label hero-eyebrow">
            Water Quality Intelligence
          </span>

          <h1 id="hero-heading" className="hero-title">
            Know what&rsquo;s in your{' '}
            <span className="hero-title-accent">water.</span>
          </h1>

          <p className="hero-description">
            Nine physicochemical readings in. Three classification models out.
            A clearer understanding of water potability.
          </p>

          <div className="hero-cta-row">
            <Link
              to="/assessment"
              className="hero-primary-cta"
              onClick={triggerWaterRipple}
            >
              <span>Test a sample</span>
              <span aria-hidden="true">→</span>
            </Link>

            <Link to="/method" className="hero-secondary-link">
              <span>Explore the methodology</span>
              <span aria-hidden="true">→</span>
            </Link>
          </div>
        </div>

        <div className="hero-visual-col">
          <div className="hero-droplet-orbit">
            {!isMobile && (
              <HeroGlassCards
                ref={glassCardsRef}
                heroRef={heroRef}
                reducedMotion={reducedMotion}
              />
            )}
            <DropletCanvas
              reducedMotion={reducedMotion}
              isMobile={isMobile}
              onEmitRippleAtPoint={handleEmitRippleAtPoint}
              onStageBoundsChange={handleStageBoundsChange}
              onDropletFrame={!isMobile ? handleDropletFrame : undefined}
            />
          </div>
        </div>
      </div>

      <div className="hero-stats-wrap">
        <div
          className="container hero-stats-grid"
          role="list"
          aria-label="Verified project summary statistics"
        >
          <div className="hero-stat-item" role="listitem">
            <span className="hero-stat-value">09</span>
            <span className="hero-stat-label">Parameters</span>
          </div>

          <div className="hero-stat-item" role="listitem">
            <span className="hero-stat-value">68.14%</span>
            <span className="hero-stat-label">SVM held-out accuracy</span>
          </div>

          <div className="hero-stat-item" role="listitem">
            <span className="hero-stat-value">656</span>
            <span className="hero-stat-label">Held-out samples</span>
          </div>

          <div className="hero-stat-item" role="listitem">
            <span className="hero-stat-value">NDWQS · WHO</span>
            <span className="hero-stat-label">References</span>
          </div>
        </div>
      </div>
    </section>
  );
}
