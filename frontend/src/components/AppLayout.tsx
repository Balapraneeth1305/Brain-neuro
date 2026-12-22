import { Activity, Box, Brain, CircleHelp, Clock3, FileText, LogOut, Upload } from 'lucide-react'
import { NavLink, Outlet, Link } from 'react-router-dom'
import { API_KEY_STORAGE_KEY } from '../api/client'
import { useApiHealth } from '../hooks/useApiHealth'

export function AppLayout() {
  const { online, error, modelVersion } = useApiHealth()

  return (
    <div className="app-shell">
      <header className="topbar">
        <Link className="brand" to="/" aria-label="NeuroTwin-3D home">
          <span className="brand-mark"><Brain size={23} /></span>
          <span className="brand-copy">
            <strong>NeuroTwin<span>-3D</span></strong>
            <small>Explainable brain imaging</small>
          </span>
        </Link>
        <nav className="main-nav" aria-label="Main navigation">
          <NavLink to="/" end>Overview</NavLink>
          <NavLink to="/upload"><Upload size={16} /> Analyze</NavLink>
          <NavLink to="/twin/upload"><Box size={16} /> 3D Twin</NavLink>
          <NavLink to="/dashboard"><Activity size={16} /> Workstation</NavLink>
          <NavLink to="/twin/history"><Clock3 size={16} /> 3D History</NavLink>
          <NavLink to="/history"><Clock3 size={16} /> History</NavLink>
          <NavLink to="/report"><FileText size={16} /> Report</NavLink>
        </nav>
        <div className="topbar-actions">
          <div
            className={`api-status ${online ? 'online' : online === false ? 'offline' : ''}`}
            title={error || (modelVersion ? `Model ${modelVersion}` : 'Backend API status')}
            aria-label={`Backend API ${online ? 'online' : online === false ? 'offline' : 'checking'}`}
          >
            <span className="status-dot" />
            {online === null ? 'Checking' : online ? 'Online' : 'Offline'}
          </div>
          <button
            className="button-logout"
            type="button"
            onClick={() => {
              sessionStorage.removeItem(API_KEY_STORAGE_KEY)
              window.location.reload()
            }}
            aria-label="Sign out"
          >
            <LogOut size={16} /> Sign out
          </button>
        </div>
      </header>

      {online === false && error && (
        <div className="api-error-banner" role="status">
          <strong>Backend unavailable</strong>
          <span>{error}</span>
        </div>
      )}
      <main className="page-content"><Outlet /></main>

      <footer className="site-footer">
        <div className="footer-inner">
          <div className="footer-brand"><Brain size={19} /><strong>NeuroTwin-3D</strong></div>
          <p>Decision-support tool for research and education. Not a substitute for a clinician.</p>
          <a href="mailto:" aria-label="About this tool"><CircleHelp size={17} /> About</a>
        </div>
      </footer>
    </div>
  )
}
