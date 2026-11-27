import { useEffect, useState } from 'react';

const MOBILE_QUERY = '(max-width: 820px)';
const COARSE_QUERY = '(pointer: coarse)';

function readProfile() {
  if (typeof window === 'undefined') {
    return { isMobile: false, isCoarsePointer: false, isLandscape: true };
  }
  return {
    isMobile: window.matchMedia(MOBILE_QUERY).matches,
    isCoarsePointer: window.matchMedia(COARSE_QUERY).matches,
    isLandscape: window.innerWidth > window.innerHeight,
  };
}

/**
 * Provides reactive desktop vs. mobile viewport & input-modality state so
 * layouts and WebGL rendering profiles stay accurately synchronized across
 * resizes and orientation changes.
 */
export function useViewportProfile() {
  const [profile, setProfile] = useState(readProfile);

  useEffect(() => {
    if (typeof window === 'undefined') return undefined;

    const update = () => {
      const next = readProfile();
      setProfile((prev) =>
        prev.isMobile === next.isMobile &&
        prev.isCoarsePointer === next.isCoarsePointer &&
        prev.isLandscape === next.isLandscape
          ? prev
          : next
      );
    };

    const mobileMq = window.matchMedia(MOBILE_QUERY);
    const coarseMq = window.matchMedia(COARSE_QUERY);

    mobileMq.addEventListener?.('change', update);
    coarseMq.addEventListener?.('change', update);
    window.addEventListener('resize', update, { passive: true });
    window.addEventListener('orientationchange', update, { passive: true });

    return () => {
      mobileMq.removeEventListener?.('change', update);
      coarseMq.removeEventListener?.('change', update);
      window.removeEventListener('resize', update);
      window.removeEventListener('orientationchange', update);
    };
  }, []);

  return profile;
}
