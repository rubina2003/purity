/**
 * Restrained click-ripple feedback for selected primary/secondary buttons.
 * Skips animation automatically when prefers-reduced-motion is active.
 */
export function triggerWaterRipple(event) {
  if (typeof window === 'undefined') return;
  if (
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  ) {
    return;
  }

  const target = event?.currentTarget;
  if (!target) return;

  const rect = target.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;

  const size = Math.max(rect.width, rect.height) * 1.4;
  const clientX = typeof event.clientX === 'number' && event.clientX !== 0
    ? event.clientX
    : rect.left + rect.width * 0.5;
  const clientY = typeof event.clientY === 'number' && event.clientY !== 0
    ? event.clientY
    : rect.top + rect.height * 0.5;

  const wave = document.createElement('span');
  wave.className = 'purity-btn-ripple';
  wave.setAttribute('aria-hidden', 'true');
  wave.style.width = `${size}px`;
  wave.style.height = `${size}px`;
  wave.style.left = `${clientX - rect.left - size / 2}px`;
  wave.style.top = `${clientY - rect.top - size / 2}px`;

  target.appendChild(wave);
  wave.addEventListener(
    'animationend',
    () => {
      wave.remove();
    },
    { once: true }
  );
}
