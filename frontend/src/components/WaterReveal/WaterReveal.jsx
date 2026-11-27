import React, { useEffect, useRef, useState } from 'react';
import './WaterReveal.css';

/**
 * Lightweight IntersectionObserver wrapper providing calm water-buoyancy
 * section entrances once per mount. Respects prefers-reduced-motion and
 * immediately unobserves after entering to avoid ongoing scroll overhead.
 */
export default function WaterReveal({
  as: Tag = 'div',
  delayMs = 0,
  className = '',
  children,
  ...rest
}) {
  const ref = useRef(null);
  const [visible, setVisible] = useState(() => {
    if (typeof window === 'undefined') return true;
    if (typeof window.matchMedia === 'function' && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      return true;
    }
    return typeof IntersectionObserver === 'undefined';
  });

  useEffect(() => {
    if (visible) return undefined;
    const node = ref.current;
    if (!node) return undefined;

    const revealIfInOrAboveViewport = () => {
      const rect = node.getBoundingClientRect();
      const viewportH = window.innerHeight || document.documentElement.clientHeight || 800;
      if (rect.top <= viewportH * 1.02) {
        setVisible(true);
        return true;
      }
      return false;
    };

    if (revealIfInOrAboveViewport()) {
      return undefined;
    }

    if (typeof IntersectionObserver === 'undefined') {
      setVisible(true);
      return undefined;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (!entry) return;
        const viewportH = window.innerHeight || document.documentElement.clientHeight || 800;
        if (entry.isIntersecting || entry.boundingClientRect.top <= viewportH) {
          setVisible(true);
          observer.unobserve(node);
        }
      },
      { threshold: 0.01, rootMargin: '0px' }
    );

    observer.observe(node);

    const onScrollOrResize = () => {
      if (revealIfInOrAboveViewport()) {
        observer.disconnect();
      }
    };

    window.addEventListener('scroll', onScrollOrResize, { passive: true });
    window.addEventListener('resize', onScrollOrResize, { passive: true });

    return () => {
      observer.disconnect();
      window.removeEventListener('scroll', onScrollOrResize);
      window.removeEventListener('resize', onScrollOrResize);
    };
  }, [visible]);

  return (
    <Tag
      ref={ref}
      className={`water-reveal ${visible ? 'water-reveal--visible' : ''} ${className}`.trim()}
      style={delayMs > 0 ? { transitionDelay: `${delayMs}ms` } : undefined}
      {...rest}
    >
      {children}
    </Tag>
  );
}
