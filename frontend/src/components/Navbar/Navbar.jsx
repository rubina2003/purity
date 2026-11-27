import React, { useEffect, useRef, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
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

const MOBILE_SCREENING_LINKS = [
  { label: 'Test a sample', to: '/assessment' },
  { label: 'Prediction History', to: '/history' },
];

const MOBILE_INFO_LINKS = [
  { label: 'Home', to: '/', end: true },
  { label: 'Method', to: '/method' },
  { label: 'Models', to: '/models' },
  { label: 'Standards', to: '/standards' },
  { label: 'About', to: '/about' },
];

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
  const isMoreActive =
    location.pathname === '/history' || location.pathname === '/about';

  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);

  const dropdownWrapRef = useRef(null);
  const moreBtnRef = useRef(null);
  const dropdownItemRefs = useRef([]);
  const mobileMenuTriggerRef = useRef(null);
  const mobileDrawerRef = useRef(null);
  const mobileCloseBtnRef = useRef(null);
  const wasMobileOpenRef = useRef(false);
  const closedByRouteRef = useRef(false);

  // Close menus automatically on route change
  useEffect(() => {
    if (wasMobileOpenRef.current) {
      closedByRouteRef.current = true;
    }
    setMobileOpen(false);
    setMoreOpen(false);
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

  // Mobile drawer body scroll lock, focus entry, focus trap, Escape dismissal, and focus return
  useEffect(() => {
    if (!mobileOpen) {
      if (wasMobileOpenRef.current) {
        wasMobileOpenRef.current = false;
        const shouldRestoreFocus = !closedByRouteRef.current;
        closedByRouteRef.current = false;
        if (shouldRestoreFocus) {
          mobileMenuTriggerRef.current?.focus();
        }
      }
      return undefined;
    }

    wasMobileOpenRef.current = true;
    closedByRouteRef.current = false;

    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const getFocusableElements = () => {
      const drawer = mobileDrawerRef.current;
      if (!drawer) return [];
      const selector =
        'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';
      return Array.from(drawer.querySelectorAll(selector)).filter(
        (el) => el.getAttribute('tabindex') !== '-1' && !el.hasAttribute('disabled')
      );
    };

    const focusDrawerTarget = () => {
      const drawer = mobileDrawerRef.current;
      if (!drawer) return;
      // Flush layout so visibility: visible is active before focusing
      void drawer.offsetHeight;
      if (mobileCloseBtnRef.current) {
        mobileCloseBtnRef.current.focus({ preventScroll: true });
      } else {
        const focusables = getFocusableElements();
        focusables[0]?.focus({ preventScroll: true });
      }
    };

    focusDrawerTarget();
    const focusRaf = window.requestAnimationFrame(() => {
      if (!mobileDrawerRef.current?.contains(document.activeElement)) {
        focusDrawerTarget();
      }
    });

    const onKeyDown = (e) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setMobileOpen(false);
        return;
      }

      if (e.key === 'Tab') {
        const focusables = getFocusableElements();
        if (focusables.length === 0) return;

        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        const active = document.activeElement;
        const insideDrawer = mobileDrawerRef.current?.contains(active);

        if (e.shiftKey) {
          if (!insideDrawer || active === first) {
            e.preventDefault();
            last.focus();
          }
        } else if (!insideDrawer || active === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);

    return () => {
      window.cancelAnimationFrame(focusRaf);
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [mobileOpen]);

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

  const useSolidDesktopPill = !isHomeRoute || scrolled;
  const useLightMobileBar = !isHomeRoute;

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
                className={`navbar-link ${isMoreActive || moreOpen ? 'navbar-link--active' : ''}`}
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

      {/* Dedicated Compact Mobile Top Bar */}
      <header
        className={`navbar-mobile-bar ${
          useLightMobileBar ? 'navbar-mobile-bar--light' : 'dark-surface'
        }`}
      >
        <Link to="/" className="navbar-brand">
          <PurityDropMark lightMode={useLightMobileBar} />
          <span>Purity</span>
        </Link>

        <div className="navbar-mobile-right">
          {location.pathname !== '/assessment' && (
            <Link to="/assessment" className="navbar-mobile-quick-cta">
              Test
            </Link>
          )}

          <button
            ref={mobileMenuTriggerRef}
            type="button"
            className="navbar-mobile-touch-btn"
            aria-expanded={mobileOpen}
            aria-controls="purity-mobile-drawer"
            aria-label="Open navigation menu"
            onClick={() => setMobileOpen(true)}
          >
            <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">
              <path
                d="M3.5 6H16.5M3.5 10H16.5M3.5 14H16.5"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
              />
            </svg>
          </button>
        </div>
      </header>

      {/* Smoothly Animated Full-Screen Mobile Navigation Drawer */}
      <div
        ref={mobileDrawerRef}
        id="purity-mobile-drawer"
        className={`navbar-mobile-fullscreen dark-surface ${
          mobileOpen ? 'navbar-mobile-fullscreen--open' : ''
        }`}
        role="dialog"
        aria-modal="true"
        aria-hidden={mobileOpen ? 'false' : 'true'}
        aria-label="Mobile navigation"
      >
        <div>
          <div className="navbar-mobile-drawer-top">
            <Link
              to="/"
              className="navbar-brand"
              tabIndex={mobileOpen ? 0 : -1}
              onClick={() => setMobileOpen(false)}
            >
              <PurityDropMark />
              <span>Purity</span>
            </Link>

            <button
              ref={mobileCloseBtnRef}
              type="button"
              className="navbar-mobile-touch-btn"
              tabIndex={mobileOpen ? 0 : -1}
              aria-label="Close navigation menu"
              onClick={() => setMobileOpen(false)}
            >
              <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">
                <path
                  d="M5 5L15 15M15 5L5 15"
                  stroke="currentColor"
                  strokeWidth="1.6"
                  strokeLinecap="round"
                />
              </svg>
            </button>
          </div>

          <nav aria-label="Mobile routes">
            <div className="navbar-mobile-group">
              <span className="mono-label navbar-mobile-group-label">Screening</span>
              <ul className="navbar-mobile-nav-list">
                {MOBILE_SCREENING_LINKS.map((item) => (
                  <li key={item.to} className="navbar-mobile-nav-item">
                    <NavLink
                      to={item.to}
                      tabIndex={mobileOpen ? 0 : -1}
                      className={({ isActive }) =>
                        `navbar-mobile-nav-link ${
                          isActive ? 'navbar-mobile-nav-link--active' : ''
                        }`
                      }
                      onClick={() => setMobileOpen(false)}
                    >
                      {({ isActive }) => (
                        <>
                          <span>{item.label}</span>
                          {isActive ? (
                            <span className="navbar-mobile-active-tag">Current</span>
                          ) : (
                            <span aria-hidden="true" style={{ opacity: 0.45 }}>
                              →
                            </span>
                          )}
                        </>
                      )}
                    </NavLink>
                  </li>
                ))}
              </ul>
            </div>

            <div className="navbar-mobile-group">
              <span className="mono-label navbar-mobile-group-label">Documentation</span>
              <ul className="navbar-mobile-nav-list">
                {MOBILE_INFO_LINKS.map((item) => (
                  <li key={item.to} className="navbar-mobile-nav-item">
                    <NavLink
                      to={item.to}
                      end={Boolean(item.end)}
                      tabIndex={mobileOpen ? 0 : -1}
                      className={({ isActive }) =>
                        `navbar-mobile-nav-link ${
                          isActive ? 'navbar-mobile-nav-link--active' : ''
                        }`
                      }
                      onClick={() => setMobileOpen(false)}
                    >
                      {({ isActive }) => (
                        <>
                          <span>{item.label}</span>
                          {isActive ? (
                            <span className="navbar-mobile-active-tag">Current</span>
                          ) : (
                            <span aria-hidden="true" style={{ opacity: 0.45 }}>
                              →
                            </span>
                          )}
                        </>
                      )}
                    </NavLink>
                  </li>
                ))}
              </ul>
            </div>
          </nav>
        </div>

        <div className="navbar-mobile-drawer-footer">
          <Link
            to="/assessment"
            tabIndex={mobileOpen ? 0 : -1}
            className="navbar-mobile-primary-cta"
            onClick={() => setMobileOpen(false)}
          >
            <span>Test a sample</span>
            <span aria-hidden="true">→</span>
          </Link>
          <p className="navbar-mobile-meta">Water Quality Intelligence</p>
        </div>
      </div>
    </>
  );
}
