import { useState } from 'react'
import { BrowserRouter, Navigate, Route, Routes, useNavigate } from 'react-router-dom'
import { API_KEY_STORAGE_KEY } from './api/client'
import { AppLayout } from './components/AppLayout'
import { AccessKeyPage } from './pages/AccessKeyPage'
import { DashboardPage } from './pages/DashboardPage'
import { DigitalTwinPage } from './pages/DigitalTwinPage'
import { LandingPage } from './pages/LandingPage'
import { HistoryPage } from './pages/HistoryPage'
import { NiftiUploadPage } from './pages/NiftiUploadPage'
import { ReportPage } from './pages/ReportPage'
import { TwinHistoryPage } from './pages/TwinHistoryPage'
import { TwinReportPage } from './pages/TwinReportPage'
import { UploadPage } from './pages/UploadPage'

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
          <Route path="twin/history" element={<TwinHistoryPage />} />
          <Route path="twin/analyses/:analysisId" element={<DigitalTwinPage />} />
          <Route path="twin/analyses/:analysisId/report" element={<TwinReportPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
