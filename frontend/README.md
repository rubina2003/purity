# Purity Frontend — Multi-Page React 18 + Vite Application

**Project:** Purity – Water Quality Classification and Potability Prediction System  
**Academic Context:** Tribhuvan University, BCA 8th Semester, Project III  
**Stack:** React 18, Vite 6, React Router DOM v6, Plain CSS (custom properties), Raw WebGL2 (GLSL ES 3.00)

---

## 1. Installation & Dependencies

Ensure **Node.js 18+** and **npm** are installed:

```bash
cd frontend
npm install
```

### Dependencies
- `react` (`^18.3.1`) & `react-dom` (`^18.3.1`) — UI rendering.
- `react-router-dom` (`^6.28.0`) — Client-side multi-page routing (`BrowserRouter`, `Routes`, `NavLink`, `Link`, active-route states, browser back/forward history, and 404 fallback). Added specifically to replace anchor-scroll sections with dedicated pages.
- `lucide-react` (`^0.468.0`) — Pre-existing dependency in `package.json`.
- Zero Tailwind CSS, Redux, or Three.js dependencies.

---

## 2. Backend API Configuration

Configure the Flask API base URL via Vite environment variables:

```bash
cp .env.example .env
```

Default `frontend/.env`:

```env
VITE_API_BASE_URL=http://localhost:5000
```

All HTTP calls live in [`src/services/api.js`](src/services/api.js) targeting the five unmodified Flask endpoints:
- `GET /api/health`
- `GET /api/models`
- `POST /api/predict`
- `GET /api/history?limit=&offset=`
- `GET /api/history/<record_id>`

---

## 3. Development Server & Production Build

```bash
# Development server (http://localhost:5173/)
npm run dev

# Production build (outputs to frontend/dist/)
npm run build

# Local preview of production build
npm run preview
```

Vite automatically handles SPA history fallback in development so direct URL entry and browser refreshes work across all routes.

---

## 4. Multi-Page Routing & Navigation Architecture

| Route | Page Component | Purpose |
|---|---|---|
| `/` | `HomePage` | Spacious editorial Hero, concise Method/Models/Standards previews, and Assessment CTA |
| `/method` | `MethodPage` | Kaggle dataset specs, missing-value imputation, manual scaling, stratified split, and workflow |
| `/models` | `ModelsPage` | Custom LR-2, SVM-3, and RF-Base architectures, Phase 4.3 held-out metrics, and score semantics |
| `/standards` | `StandardsPage` | Verified static Nepal NDWQS 2079 & WHO (4th Ed.) reference limits and `Solids` vs. TDS caveat |
| `/about` | `AboutPage` | Background, scope, technology stack, academic context, limitations, and disclaimer |
| `/assessment` | `AssessmentPage` | Canonical 9-feature live assessment form and 3-model prediction results |
| `/history` | `HistoryPage` | Paginated MySQL prediction archive and individual record inspection modal |
| `*` | `NotFoundPage` | Clean 404 route fallback |

### Desktop vs. Mobile Navigation
- **Desktop (`> 820px`):** Floating glass pill navbar with Purity drop mark (`/`), `Method` (`/method`), `Models` (`/models`), `Standards` (`/standards`), `About` (`/about`), active-route highlighting, and primary `Test a sample` CTA (`/assessment`). Automatically adapts surface contrast on dark hero vs. light inner pages.
- **Mobile (`<= 820px`):** Dedicated compact full-width top bar (`62px`) with Purity mark, quick `Test` CTA, and `44×44px` touch menu button opening a **full-screen navigation drawer** (`role="dialog"`, `aria-modal="true"`) that locks background scroll, highlights the active route, closes on route navigation or `Escape`, and prevents horizontal overflow.

---

## 5. Desktop & Mobile Rendering Approach

Desktop and mobile share all API services (`src/services/api.js`), dataset metadata (`src/config/waterData.js`), and validation/business logic while using dedicated presentation layouts:

- **Mobile Hero (`<= 820px`):** Dedicated vertical hierarchy (eyebrow → mobile-scaled headline → concise copy → full-width `Test a sample` CTA → secondary link → separate centered droplet stage underneath → compact 2×2 statistics strip).
- **Mobile Assessment:** Single-column form with `48px` touch inputs (`16px` font to avoid mobile browser zoom), full-width `52px` submit CTA, and vertically stacked model verdict cards.
- **Mobile History:** Replaces the wide desktop table with dedicated touch-friendly record cards displaying record ID, timestamp, key readings, compact 3-model verdict pills, and a full-width `Inspect details →` button.
- **Mobile Standards:** Renders dedicated single-column regulatory reference cards on narrow viewports while retaining the full multi-column comparison table on desktop.

---

## 6. WebGL2 Architecture & Desktop/Mobile Animation Profiles

Both `RippleCanvas` and `DropletCanvas` are implemented in raw **WebGL2 (GLSL ES 3.00)** and driven by `useViewportProfile()` and [`src/config/physicsConstants.js`](src/config/physicsConstants.js).

### Responsive Corrections & Stability
1. **Aspect-Invariant Projection (`DropletCanvas`):** Normalizes ray coordinates against `min(u_resolution.x, u_resolution.y)` instead of raw aspect ratio, preventing stretched or clipped teardrop geometry across desktop, portrait mobile, and landscape orientation switches.
2. **Aspect-Normalized Wave Distance & Dynamic Focal Point (`RippleCanvas`):** Scales wave UV deltas by `(width/minDim, height/minDim)` so ripples remain circular on every aspect ratio, and tracks the live bounding center of `DropletCanvas` so ambient drops and radial lighting align behind the droplet on both desktop and mobile.
3. **`ResizeObserver` & `orientationchange` Sync:** Both canvases observe container resize and orientation changes to keep CSS dimensions, drawing-buffer sizes, and `gl.viewport` strictly synchronized.
4. **Non-Blocking Touch Handling:** Uses passive pointer listeners and `touch-action: pan-y` without `preventDefault()` so normal vertical page scrolling is never obstructed; mobile touch scroll drags do not trigger erratic droplet wobble.
5. **Lifecycle Safety:** `IntersectionObserver` pauses `requestAnimationFrame` off-screen, and React cleanup deletes WebGL programs, VAOs, VBOs, textures, and FBOs cleanly when navigating away from `/` and returning.

### Desktop vs. Mobile Configuration (`src/config/physicsConstants.js`)

| Parameter | Desktop (`> 820px`) | Mobile (`<= 820px`) |
|---|---|---|
| Ripple Grid Resolution | `512 × 512` | `256 × 256` |
| Ripple / Droplet Max DPR | `2.0` | `1.5` |
| Ripple Substeps per Frame | `2` | `1` |
| Ripple Pointer / Click Radius | `0.032` / `0.052` | `0.055` / `0.072` |
| Ripple Refraction / Specular | `0.022` / `0.19` | `0.015` / `0.13` |
| Droplet Raymarch / Chord Steps | `48` / `10` | `32` / `6` |
| Droplet Spring Stiffness / Damping | `136.0` / `8.8` | `118.0` / `10.6` |
| Droplet Max Offset / Max Satellites | `0.095` / `4` | `0.045` / `2` |
| Chromatic Dispersion | `0.006` | `0.002` |

---

## 7. WebGL & Reduced-Motion Fallback Behavior

- **`prefers-reduced-motion: reduce`:** Disables both WebGL simulation loops, renders a static radial deep-blue backdrop and an architectural SVG teardrop with static hairline rings, and disables ring pulse animations.
- **Missing WebGL2 or `EXT_color_buffer_float`:** Automatically falls back to the static CSS/SVG Hero visuals with zero blank/broken canvases and zero impact on routing, prediction inference, or MySQL history retrieval.
