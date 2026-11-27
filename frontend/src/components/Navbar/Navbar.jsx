import React, { useEffect, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import './Navbar.css';

const DESKTOP_NAV_ITEMS = [
  { label: 'Method', to: '/method' },
  { label: 'Models', to: '/models' },
  { label: 'Standards', to: '/standards' },
  { label: 'About', to: '/about' },
];

const MOBILE_NAV_ITEMS = [
  { label: 'Home', to: '/', end: true },
  { label: 'Method', to: '/method' },
  { label: 'Models', to: '/models' },
  { label: 'Standards', to: '/standards' },
  { label: 'Prediction History', to: '/history' },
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

  const [scrolled, setScrolled] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  // Close drawer automatically whenever route changes
  useEffect(() => {
    setMobileOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 40);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  // Lock background scroll & handle Escape dismissal when mobile drawer is open
  useEffect(() => {
    if (!mobileOpen) return undefined;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const onKeyDown = (e) => {
      if (e.key === 'Escape') {
        setMobileOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);

    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [mobileOpen]);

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

          <ul className="navbar-links">
            {DESKTOP_NAV_ITEMS.map((item) => (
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

          <NavLink
            to="/assessment"
            className={({ isActive }) =>
              `navbar-cta ${isActive ? 'navbar-cta--active' : ''}`
            }
          >
            Test a sample
          </NavLink>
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

      {/* Full-Screen Dedicated Mobile Navigation Panel */}
      {mobileOpen && (
        <div
          id="purity-mobile-drawer"
          className="navbar-mobile-fullscreen dark-surface"
          role="dialog"
          aria-modal="true"
          aria-label="Mobile navigation"
        >
          <div>
            <div className="navbar-mobile-drawer-top">
              <Link
                to="/"
                className="navbar-brand"
                onClick={() => setMobileOpen(false)}
              >
                <PurityDropMark />
                <span>Purity</span>
              </Link>

              <button
                type="button"
                className="navbar-mobile-touch-btn"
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
              <ul className="navbar-mobile-nav-list">
                {MOBILE_NAV_ITEMS.map((item) => (
                  <li key={item.to} className="navbar-mobile-nav-item">
                    <NavLink
                      to={item.to}
                      end={Boolean(item.end)}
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
            </nav>
          </div>

          <div className="navbar-mobile-drawer-footer">
            <Link
              to="/assessment"
              className="navbar-mobile-primary-cta"
              onClick={() => setMobileOpen(false)}
            >
              <span>Test a sample</span>
              <span aria-hidden="true">→</span>
            </Link>
            <p className="navbar-mobile-meta">
              Water Quality Classification · Project III
            </p>
          </div>
        </div>
      )}
    </>
  );
}
