import React, { useEffect, useRef, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import {
  BookOpen,
  Cpu,
  FlaskConical,
  History,
  Home,
  Info,
  LayoutGrid,
  Scale,
  X,
} from 'lucide-react';
import { triggerWaterRipple } from '../../utils/waterRipple';
import './Navbar.css';

const PRIMARY_DESKTOP_LINKS = [
  { label: 'Method', to: '/method' },
  { label: 'Models', to: '/models' },
  { label: 'Standards', to: '/standards' },
];

const MORE_DROPDOWN_ITEMS = [
  {
    label: 'Prediction History',
    to: '/history',
    description: 'Browse and inspect stored water sample assessments.',
  },
  {
    label: 'About Purity',
    to: '/about',
    description: 'Product scope, architecture, and screening limitations.',
  },
];

const MOBILE_PRIMARY_TABS = [
  { label: 'Home', to: '/', end: true, icon: Home },
  { label: 'Models', to: '/models', icon: Cpu },
  { label: 'Test', to: '/assessment', icon: FlaskConical, isPrimaryAction: true },
  { label: 'History', to: '/history', icon: History },
];

const MOBILE_MORE_ITEMS = [
  {
    label: 'Method',
    to: '/method',
    description: 'Data pipeline, imputation & validation.',
    icon: BookOpen,
  },
  {
    label: 'Standards',
    to: '/standards',
    description: 'NDWQS 2079 & WHO drinking-water limits.',
    icon: Scale,
  },
  {
    label: 'About Purity',
    to: '/about',
    description: 'System scope, stack & screening caveats.',
    icon: Info,
  },
];

const ROUTE_TITLES = {
  '/': 'Water Intelligence',
  '/assessment': 'Sample Assessment',
  '/models': 'Classifier Models',
  '/history': 'Prediction History',
  '/method': 'Methodology',
  '/standards': 'Water Standards',
  '/about': 'About Purity',
};

function PurityDropMark({ lightMode = false }) {
  return (
    <svg
      className="navbar-drop-mark"
      viewBox="0 0 20 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <path
        d="M10 1.8C10 1.8 2.8 10.5 2.8 15.6C2.8 19.6 6.02 22.6 10 22.6C13.98 22.6 17.2 19.6 17.2 15.6C17.2 10.5 10 1.8 10 1.8Z"
        fill={lightMode ? 'rgba(47, 75, 192, 0.14)' : 'rgba(157, 187, 255, 0.22)'}
        stroke={lightMode ? '#2F4BC0' : '#BFD6FF'}
        strokeWidth="1.4"
      />
      <path
        d="M7.2 14.5C7.2 16.5 8.5 18.2 10.3 18.7"
        stroke={lightMode ? '#07102E' : '#F1F4FA'}
        strokeWidth="1.3"
        strokeLinecap="round"
      />
    </svg>
  );
}

export default function Navbar() {
  const location = useLocation();
  const isHomeRoute = location.pathname === '/';
  const isDesktopMoreActive =
    location.pathname === '/history' || location.pathname === '/about';
  const isMobileMoreActive = MOBILE_MORE_ITEMS.some(
    (item) => item.to === location.pathname
  );

  const [scrolled, setScrolled] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const [mobileMoreOpen, setMobileMoreOpen] = useState(false);

  const dropdownWrapRef = useRef(null);
  const moreBtnRef = useRef(null);
  const dropdownItemRefs = useRef([]);

  const mobileNavShellRef = useRef(null);
  const mobileMoreBtnRef = useRef(null);
  const mobileMoreItemRefs = useRef([]);

  // Close menus automatically on route change
  useEffect(() => {
    setMoreOpen(false);
    setMobileMoreOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 40);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  // Desktop dropdown outside-click & Escape dismissal
  useEffect(() => {
    if (!moreOpen) return undefined;

    const handlePointerDown = (e) => {
      if (dropdownWrapRef.current && !dropdownWrapRef.current.contains(e.target)) {
        setMoreOpen(false);
      }
    };

    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        setMoreOpen(false);
        moreBtnRef.current?.focus();
      }
    };

    document.addEventListener('mousedown', handlePointerDown);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [moreOpen]);

  // Mobile bottom "More" sheet outside-tap & Escape dismissal
  useEffect(() => {
    if (!mobileMoreOpen) return undefined;

    const handlePointerDown = (e) => {
      if (
        mobileNavShellRef.current &&
        !mobileNavShellRef.current.contains(e.target)
      ) {
        setMobileMoreOpen(false);
      }
    };

    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setMobileMoreOpen(false);
        mobileMoreBtnRef.current?.focus();
      }
    };

    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('touchstart', handlePointerDown, { passive: true });
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('touchstart', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [mobileMoreOpen]);

  const handleMoreTriggerKeyDown = (e) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setMoreOpen(true);
      window.requestAnimationFrame(() => {
        dropdownItemRefs.current[0]?.focus();
      });
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setMoreOpen(true);
      window.requestAnimationFrame(() => {
        dropdownItemRefs.current[MORE_DROPDOWN_ITEMS.length - 1]?.focus();
      });
    }
  };

  const handleDropdownItemKeyDown = (e, idx) => {
    const count = MORE_DROPDOWN_ITEMS.length;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      dropdownItemRefs.current[(idx + 1) % count]?.focus();
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      dropdownItemRefs.current[(idx - 1 + count) % count]?.focus();
    } else if (e.key === 'Home') {
      e.preventDefault();
      dropdownItemRefs.current[0]?.focus();
    } else if (e.key === 'End') {
      e.preventDefault();
      dropdownItemRefs.current[count - 1]?.focus();
    }
  };

  const handleMobileMoreTriggerKeyDown = (e) => {
    if (e.key === 'ArrowUp') {
      e.preventDefault();
      setMobileMoreOpen(true);
      window.requestAnimationFrame(() => {
        mobileMoreItemRefs.current[MOBILE_MORE_ITEMS.length - 1]?.focus();
      });
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      setMobileMoreOpen(true);
      window.requestAnimationFrame(() => {
        mobileMoreItemRefs.current[0]?.focus();
      });
    }
  };

  const handleMobileMoreItemKeyDown = (e, idx) => {
    const count = MOBILE_MORE_ITEMS.length;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      mobileMoreItemRefs.current[(idx + 1) % count]?.focus();
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      mobileMoreItemRefs.current[(idx - 1 + count) % count]?.focus();
    } else if (e.key === 'Home') {
      e.preventDefault();
      mobileMoreItemRefs.current[0]?.focus();
    } else if (e.key === 'End') {
      e.preventDefault();
      mobileMoreItemRefs.current[count - 1]?.focus();
    }
  };

  const useSolidDesktopPill = !isHomeRoute || scrolled;
  const useLightMobileBar = !isHomeRoute;
  const currentMobileSubtitle =
    ROUTE_TITLES[location.pathname] || 'Water Intelligence';

  return (
    <>
      {/* Desktop Floating Glass Pill */}
      <header className="navbar-desktop-shell dark-surface">
        <nav
          className={`navbar-pill ${useSolidDesktopPill ? 'navbar-pill--solid' : ''}`}
          aria-label="Primary navigation"
        >
          <Link to="/" className="navbar-brand">
            <PurityDropMark />
            <span>Purity</span>
          </Link>

          <div className="navbar-center-group">
            <ul className="navbar-links">
              {PRIMARY_DESKTOP_LINKS.map((item) => (
                <li key={item.to}>
                  <NavLink
                    to={item.to}
                    className={({ isActive }) =>
                      `navbar-link ${isActive ? 'navbar-link--active' : ''}`
                    }
                  >
                    {item.label}
                  </NavLink>
                </li>
              ))}
            </ul>

            <div className="navbar-dropdown-wrap" ref={dropdownWrapRef}>
              <button
                ref={moreBtnRef}
                type="button"
                className={`navbar-link ${
                  isDesktopMoreActive || moreOpen ? 'navbar-link--active' : ''
                }`}
                aria-haspopup="menu"
                aria-expanded={moreOpen}
                aria-controls="navbar-more-menu"
                onClick={() => setMoreOpen((prev) => !prev)}
                onKeyDown={handleMoreTriggerKeyDown}
              >
                <span>More</span>
                <svg
                  className={`navbar-chevron ${moreOpen ? 'navbar-chevron--open' : ''}`}
                  viewBox="0 0 12 12"
                  fill="none"
                  aria-hidden="true"
                >
                  <path
                    d="M2.5 4.25L6 7.75L9.5 4.25"
                    stroke="currentColor"
                    strokeWidth="1.4"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </button>

              {moreOpen && (
                <div
                  id="navbar-more-menu"
                  className="navbar-dropdown-menu"
                  role="menu"
                  aria-label="Additional pages"
                >
                  {MORE_DROPDOWN_ITEMS.map((item, idx) => {
                    const active = location.pathname === item.to;
                    return (
                      <Link
                        key={item.to}
                        ref={(el) => {
                          dropdownItemRefs.current[idx] = el;
                        }}
                        to={item.to}
                        role="menuitem"
                        className={`navbar-dropdown-item ${
                          active ? 'navbar-dropdown-item--active' : ''
                        }`}
                        onClick={() => setMoreOpen(false)}
                        onKeyDown={(e) => handleDropdownItemKeyDown(e, idx)}
                      >
                        <span className="navbar-dropdown-item-top">
                          <span>{item.label}</span>
                          {active && (
                            <span
                              className="navbar-dropdown-active-dot"
                              aria-label="Current page"
                            />
                          )}
                        </span>
                        <span className="navbar-dropdown-item-sub">
                          {item.description}
                        </span>
                      </Link>
                    );
                  })}
                </div>
              )}
            </div>
          </div>

          <div className="navbar-right-group">
            <span className="navbar-divider" aria-hidden="true" />
            <NavLink
              to="/assessment"
              onClick={triggerWaterRipple}
              className={({ isActive }) =>
                `navbar-cta ${isActive ? 'navbar-cta--active' : ''}`
              }
            >
              Test a sample
            </NavLink>
          </div>
        </nav>
      </header>

      {/* Compact Mobile Top Brand Bar (no sidebar trigger) */}
      <header
        className={`navbar-mobile-bar ${
          useLightMobileBar ? 'navbar-mobile-bar--light' : 'dark-surface'
        }`}
      >
        <Link to="/" className="navbar-brand">
          <PurityDropMark lightMode={useLightMobileBar} />
          <span>Purity</span>
        </Link>

        <span className="mono-label navbar-mobile-route-label">
          {currentMobileSubtitle}
        </span>
      </header>

      {/* Mobile Bottom Navigation Bar & Compact Upward "More" Menu (<= 820px) */}
      <div
        className="navbar-mobile-bottom-shell dark-surface"
        ref={mobileNavShellRef}
      >
        {mobileMoreOpen && (
          <div
            id="purity-mobile-more-menu"
            className="navbar-mobile-more-sheet"
            role="menu"
            aria-label="More pages"
          >
            <div className="navbar-mobile-more-header">
              <span className="mono-label navbar-mobile-more-kicker">
                Documentation &amp; Info
              </span>
            </div>
            <div className="navbar-mobile-more-list">
              {MOBILE_MORE_ITEMS.map((item, idx) => {
                const Icon = item.icon;
                const active = location.pathname === item.to;
                return (
                  <Link
                    key={item.to}
                    ref={(el) => {
                      mobileMoreItemRefs.current[idx] = el;
                    }}
                    to={item.to}
                    role="menuitem"
                    className={`navbar-mobile-more-item ${
                      active ? 'navbar-mobile-more-item--active' : ''
                    }`}
                    onClick={() => setMobileMoreOpen(false)}
                    onKeyDown={(e) => handleMobileMoreItemKeyDown(e, idx)}
                  >
                    <span className="navbar-mobile-more-icon" aria-hidden="true">
                      <Icon size={18} strokeWidth={1.75} />
                    </span>
                    <span className="navbar-mobile-more-text">
                      <span className="navbar-mobile-more-title">
                        <span>{item.label}</span>
                        {active && (
                          <span
                            className="navbar-dropdown-active-dot"
                            aria-label="Current page"
                          />
                        )}
                      </span>
                      <span className="navbar-mobile-more-desc">
                        {item.description}
                      </span>
                    </span>
                  </Link>
                );
              })}
            </div>
          </div>
        )}

        <nav
          className="navbar-mobile-bottom-bar"
          aria-label="Mobile navigation"
        >
          {MOBILE_PRIMARY_TABS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={Boolean(item.end)}
                onClick={(e) => {
                  setMobileMoreOpen(false);
                  if (item.isPrimaryAction) {
                    triggerWaterRipple(e);
                  }
                }}
                className={({ isActive }) =>
                  [
                    'navbar-bottom-item',
                    item.isPrimaryAction ? 'navbar-bottom-item--primary' : '',
                    isActive ? 'navbar-bottom-item--active' : '',
                  ]
                    .filter(Boolean)
                    .join(' ')
                }
              >
                <span className="navbar-bottom-icon" aria-hidden="true">
                  <Icon size={19} strokeWidth={1.85} />
                </span>
                <span className="navbar-bottom-label">{item.label}</span>
              </NavLink>
            );
          })}

          <button
            ref={mobileMoreBtnRef}
            type="button"
            className={`navbar-bottom-item ${
              isMobileMoreActive || mobileMoreOpen
                ? 'navbar-bottom-item--active'
                : ''
            }`}
            aria-haspopup="menu"
            aria-expanded={mobileMoreOpen}
            aria-controls="purity-mobile-more-menu"
            onClick={() => setMobileMoreOpen((prev) => !prev)}
            onKeyDown={handleMobileMoreTriggerKeyDown}
          >
            <span className="navbar-bottom-icon" aria-hidden="true">
              {mobileMoreOpen ? (
                <X size={19} strokeWidth={1.9} />
              ) : (
                <LayoutGrid size={19} strokeWidth={1.85} />
              )}
              {isMobileMoreActive && !mobileMoreOpen && (
                <span className="navbar-bottom-more-dot" />
              )}
            </span>
            <span className="navbar-bottom-label">More</span>
          </button>
        </nav>
      </div>
    </>
  );
}
