import { lazy, Suspense } from 'react'
import { BrowserRouter, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import { ToastProvider } from './components/Toast'
import { Spinner } from './components/ui'

const Dashboard = lazy(() => import('./pages/Dashboard'))
const Predict = lazy(() => import('./pages/Predict'))
const Students = lazy(() => import('./pages/Students'))
const Analytics = lazy(() => import('./pages/Analytics'))
const Datasets = lazy(() => import('./pages/Datasets'))
const Experiments = lazy(() => import('./pages/Experiments'))
const Monitoring = lazy(() => import('./pages/Monitoring'))
const Pipeline = lazy(() => import('./pages/Pipeline'))
const SettingsPage = lazy(() => import('./pages/Settings'))
const NotFound = lazy(() => import('./pages/NotFound'))

function PageLoader() {
  return (
    <div className="grid min-h-[50vh] place-items-center">
      <div className="flex items-center gap-3 text-sm text-muted">
        <Spinner /> Loading page…
      </div>
    </div>
  )
}

export default function App() {
  return (
    <ToastProvider>
      <BrowserRouter>
        <Suspense fallback={<PageLoader />}>
          <Routes>
            <Route element={<Layout />}>
              <Route index element={<Dashboard />} />
              <Route path="predict" element={<Predict />} />
              <Route path="students" element={<Students />} />
              <Route path="analytics" element={<Analytics />} />
              <Route path="datasets" element={<Datasets />} />
              <Route path="experiments" element={<Experiments />} />
              <Route path="monitoring" element={<Monitoring />} />
              <Route path="pipeline" element={<Pipeline />} />
              <Route path="settings" element={<SettingsPage />} />
              <Route path="*" element={<NotFound />} />
            </Route>
          </Routes>
        </Suspense>
      </BrowserRouter>
    </ToastProvider>
  )
}
