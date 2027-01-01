import { Activity, Box, Brain, CircleHelp, Clock3, FileText, KeyRound, LogOut, Upload } from 'lucide-react'
import { NavLink, Outlet, Link } from 'react-router-dom'
import { useApiHealth } from '../hooks/useApiHealth'

interface AppLayoutProps {
  authenticated?: boolean
  onSignOut?: () => void
}

export function AppLayout({ authenticated = false, onSignOut }: AppLayoutProps) {
  const { online, error, modelVersion, databaseStatus, missingModels } = useApiHealth()

  return (
    <div className="app-shell">
      <header className="topbar">
        <Link className="brand" to="/" aria-label="NeuroTwin-3D home">
          <span className="brand-mark"><Brain size={21} /></span>
          <span className="brand-copy">
            <strong>NeuroTwin<span>-3D</span></strong>
            <small>Explainable brain imaging</small>
          </span>
        </Link>
        <nav className="main-nav" aria-label="Main navigation">
          <NavLink to="/" end>Overview</NavLink>
          <NavLink to="/twin/upload"><Box size={15} /> 3D Twin</NavLink>
          <NavLink to="/upload"><Upload size={15} /> 2D H5</NavLink>
          <NavLink to="/dashboard"><Activity size={15} /> Workstation</NavLink>
          <NavLink to="/twin/history"><Clock3 size={15} /> 3D History</NavLink>
          <NavLink to="/history"><Clock3 size={15} /> History</NavLink>
          <NavLink to="/report"><FileText size={15} /> Report</NavLink>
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
          {authenticated ? (
            <button
              className="button-logout"
              type="button"
              onClick={onSignOut}
              aria-label="Sign out"
            >
              <LogOut size={15} /> Sign out
            </button>
          ) : (
            <Link className="button-logout" to="/connect">
              <KeyRound size={15} /> API Key
            </Link>
          )}
        </div>
      </header>

      {online === false && error && (
        <div className="api-error-banner" role="status">
          <strong>{
            databaseStatus === 'not_configured'
              ? 'Database not configured'
              : databaseStatus === 'unavailable'
                ? 'Database unavailable'
                : missingModels.length > 0
                  ? 'Model checkpoint unavailable'
                  : 'Backend unreachable'
          }</strong>
          <span>{error}</span>
        </div>
      )}
      <main className="page-content"><Outlet /></main>

      <footer className="site-footer">
        <div className="footer-inner">
          <div className="footer-brand"><Brain size={19} /><strong>NeuroTwin-3D</strong></div>
          <p>Decision-support tool for research and education. Not a substitute for a clinician.</p>
          <Link to="/#workflow" aria-label="About this workflow"><CircleHelp size={17} /> About</Link>
        </div>
      </footer>
    </div>
  )
}
