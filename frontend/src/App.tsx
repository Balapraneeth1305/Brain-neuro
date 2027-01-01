import { lazy, Suspense, useState } from 'react'
import { BrowserRouter, Navigate, Route, Routes, useNavigate } from 'react-router-dom'
import { API_KEY_STORAGE_KEY } from './api/client'
import { AppLayout } from './components/AppLayout'
import { AccessKeyPage } from './pages/AccessKeyPage'
import { LandingPage } from './pages/LandingPage'

const DashboardPage = lazy(() => import('./pages/DashboardPage').then(m => ({ default: m.DashboardPage })))
const DigitalTwinPage = lazy(() => import('./pages/DigitalTwinPage').then(m => ({ default: m.DigitalTwinPage })))
const HistoryPage = lazy(() => import('./pages/HistoryPage').then(m => ({ default: m.HistoryPage })))
const NiftiUploadPage = lazy(() => import('./pages/NiftiUploadPage').then(m => ({ default: m.NiftiUploadPage })))
const ReportPage = lazy(() => import('./pages/ReportPage').then(m => ({ default: m.ReportPage })))
const TwinHistoryPage = lazy(() => import('./pages/TwinHistoryPage').then(m => ({ default: m.TwinHistoryPage })))
const TwinReportPage = lazy(() => import('./pages/TwinReportPage').then(m => ({ default: m.TwinReportPage })))
const UploadPage = lazy(() => import('./pages/UploadPage').then(m => ({ default: m.UploadPage })))
const ResearchExamplePage = lazy(() => import('./pages/ResearchExamplePage').then(m => ({ default: m.ResearchExamplePage })))

function ConnectRoute({ onAuthenticated }: { onAuthenticated: () => void }) {
  const navigate = useNavigate()
  return (
    <AccessKeyPage
      onAuthenticated={() => {
        onAuthenticated()
        navigate('/', { replace: true })
      }}
      onCancel={() => navigate('/')}
    />
  )
}

export default function App() {
  const [authenticated, setAuthenticated] = useState(
    () => Boolean(sessionStorage.getItem(API_KEY_STORAGE_KEY)),
  )

  return (
    <BrowserRouter>
      <Suspense fallback={<div className="page-narrow" role="status">Loading workstation…</div>}>
      <Routes>
        <Route
          path="/connect"
          element={<ConnectRoute onAuthenticated={() => setAuthenticated(true)} />}
        />
        <Route
          element={
            <AppLayout
              authenticated={authenticated}
              onSignOut={() => {
                sessionStorage.removeItem(API_KEY_STORAGE_KEY)
                setAuthenticated(false)
              }}
            />
          }
        >
          <Route index element={<LandingPage />} />
          <Route path="upload" element={<UploadPage />} />
          <Route path="dashboard" element={<DashboardPage />} />
          <Route path="history" element={<HistoryPage />} />
          <Route path="report" element={<ReportPage />} />
          <Route path="twin/upload" element={<NiftiUploadPage />} />
          <Route path="twin/example" element={<ResearchExamplePage />} />
          <Route path="twin/history" element={<TwinHistoryPage />} />
          <Route path="twin/analyses/:analysisId" element={<DigitalTwinPage />} />
          <Route path="twin/analyses/:analysisId/report" element={<TwinReportPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
      </Suspense>
    </BrowserRouter>
  )
}
