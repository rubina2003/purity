/**
 * Tunable desktop and mobile rendering/physics profiles for Purity's
 * WebGL2 hero simulations (RippleCanvas and DropletCanvas).
 *
 * Adjust constants here to tune visual behavior independently for desktop
 * and mobile viewports without editing shader or component logic.
 */

export const RIPPLE_CONFIG = {
  desktop: {
    resolution: 512,
    maxDpr: 2,
    damping: 0.985,
    waveSpeedSq: 0.21,
    /** Normalized radius measured against min(width, height) */
    pointerRadius: 0.032,
    pointerStrength: 0.28,
    clickRadius: 0.052,
    clickImpulse: 0.56,
    refractionStrength: 0.022,
    specularPower: 96.0,
    specularIntensity: 0.19,
    crestTintIntensity: 0.042,
    ambientDropInterval: 4.4,
    simSubsteps: 2,
  },
  mobile: {
    resolution: 256,
    maxDpr: 1.5,
    damping: 0.982,
    waveSpeedSq: 0.20,
    /** Calibrated to min(width, height) so touch ripples stay proportionate on narrow screens */
    pointerRadius: 0.055,
    pointerStrength: 0.16,
    clickRadius: 0.072,
    clickImpulse: 0.34,
    refractionStrength: 0.015,
    specularPower: 84.0,
    specularIntensity: 0.13,
    crestTintIntensity: 0.032,
    ambientDropInterval: 5.2,
    simSubsteps: 1,
  },
};

export const DROPLET_CONFIG = {
  desktop: {
    maxDpr: 2,
    fixedDt: 1 / 120,
    springStiffness: 136.0,
    springDamping: 8.8,
    positionStiffness: 42.0,
    positionDamping: 9.4,
    maxOffset: 0.095,
    velocityExcitation: 0.38,
    clickExcitation: 0.22,
    idleBreathingHz: 0.38,
    idleFloatAmplitude: 0.02,
    waterIOR: 1.333,
    satelliteSpeedThreshold: 1.45,
    maxSatellites: 4,
    raymarchSteps: 48,
    chordSteps: 10,
    dispersion: 0.006,
    dropletScale: 1.0,
  },
  mobile: {
    maxDpr: 1.5,
    fixedDt: 1 / 90,
    springStiffness: 118.0,
    springDamping: 10.6,
    positionStiffness: 34.0,
    positionDamping: 11.2,
    maxOffset: 0.045,
    velocityExcitation: 0.16,
    clickExcitation: 0.15,
    idleBreathingHz: 0.34,
    idleFloatAmplitude: 0.015,
    waterIOR: 1.333,
    satelliteSpeedThreshold: 2.4,
    maxSatellites: 2,
    raymarchSteps: 32,
    chordSteps: 6,
    dispersion: 0.002,
    dropletScale: 0.96,
  },
};

// Named aliases preserved for documentation clarity
export const RIPPLE_CONSTANTS = RIPPLE_CONFIG.desktop;
export const DROPLET_CONSTANTS = DROPLET_CONFIG.desktop;
