import React from 'react';
import './Skeleton.css';

/**
 * Shared shimmer skeleton primitive matching Purity's editorial palette.
 * Disables shimmer automatically under prefers-reduced-motion.
 */
export default function Skeleton({
  width = '100%',
  height = '16px',
  radius,
  variant = 'light',
  pill = false,
  inline = false,
  className = '',
  style = {},
}) {
  const classes = [
    'purity-skeleton',
    variant === 'dark' ? 'purity-skeleton--dark' : '',
    pill ? 'purity-skeleton--pill' : '',
    inline ? 'purity-skeleton--inline' : '',
    className,
  ]
    .filter(Boolean)
    .join(' ');

  return (
    <span
      className={classes}
      aria-hidden="true"
      style={{
        width,
        height,
        ...(radius ? { borderRadius: radius } : {}),
        ...style,
      }}
    />
  );
}
