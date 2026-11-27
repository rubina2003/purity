import React, { useCallback, useEffect, useState } from 'react';
import { Route, Routes, useLocation } from 'react-router-dom';
import Navbar from './components/Navbar/Navbar';
import Footer from './components/Footer/Footer';
import HomePage from './pages/HomePage';
import MethodPage from './pages/MethodPage';
import ModelsPage from './pages/ModelsPage';
import StandardsPage from './pages/StandardsPage';
import AboutPage from './pages/AboutPage';
import AssessmentPage from './pages/AssessmentPage';
import HistoryPage from './pages/HistoryPage';
import NotFoundPage from './pages/NotFoundPage';
import { useReducedMotion } from './hooks/useReducedMotion';
import { useViewportProfile } from './hooks/useViewportProfile';
import {
  fetchHealth,
  fetchModelInfo,
  submitPrediction,
} from './services/api';

function ScrollToTopOnRouteChange() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: 'auto' });
  }, [pathname]);
  return null;
}

export default function App() {
  const reducedMotion = useReducedMotion();
  const { isMobile } = useViewportProfile();

  // Shared live backend metadata
  const [healthStatus, setHealthStatus] = useState(null);
  const [healthError, setHealthError] = useState('');
  const [liveModelInfo, setLiveModelInfo] = useState(null);

  // Shared assessment & history state
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [predictionResponse, setPredictionResponse] = useState(null);
  const [predictionError, setPredictionError] = useState('');
  const [historyRefreshKey, setHistoryRefreshKey] = useState(0);

  useEffect(() => {
    let active = true;

    async function bootstrapBackendMetadata() {
      try {
        const health = await fetchHealth();
        if (active) {
          setHealthStatus(health);
          setHealthError('');
        }
      } catch (err) {
        if (active) {
          setHealthStatus(null);
          setHealthError(err?.message || 'Backend unreachable');
        }
      }

      try {
        const modelInfo = await fetchModelInfo();
        if (active) {
          setLiveModelInfo(modelInfo);
        }
      } catch {
        // ModelsPage gracefully displays verified Phase 4.3/5 specs if offline
      }
    }

    bootstrapBackendMetadata();
    return () => {
      active = false;
    };
  }, []);

  const handleSubmitAssessment = useCallback(async (featuresPayload) => {
    setIsSubmitting(true);
    setPredictionError('');
    try {
      const response = await submitPrediction(featuresPayload);
      setPredictionResponse(response);
      if (response?.history_saved) {
        setHistoryRefreshKey((k) => k + 1);
      }
    } catch (err) {
      setPredictionError(
        err?.message || 'Failed to compute prediction from the Purity backend.'
      );
    } finally {
      setIsSubmitting(false);
    }
  }, []);

  return (
    <>
      <ScrollToTopOnRouteChange />

      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <Navbar />

      <main id="main-content">
        <Routes>
          <Route
            path="/"
            element={
              <HomePage reducedMotion={reducedMotion} isMobile={isMobile} />
            }
          />
          <Route path="/method" element={<MethodPage />} />
          <Route
            path="/models"
            element={<ModelsPage liveModelInfo={liveModelInfo} />}
          />
          <Route path="/standards" element={<StandardsPage />} />
          <Route path="/about" element={<AboutPage />} />
          <Route
            path="/assessment"
            element={
              <AssessmentPage
                onSubmitAssessment={handleSubmitAssessment}
                isSubmitting={isSubmitting}
                predictionResponse={predictionResponse}
                apiError={predictionError}
              />
            }
          />
          <Route
            path="/history"
            element={<HistoryPage refreshKey={historyRefreshKey} />}
          />
          <Route path="*" element={<NotFoundPage />} />
        </Routes>
      </main>

      <Footer healthStatus={healthStatus} healthError={healthError} />
    </>
  );
}
