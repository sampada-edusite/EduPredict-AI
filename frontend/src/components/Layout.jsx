import { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation, Link } from 'react-router-dom'
import {
  Activity, BarChart3, Database, FlaskConical, GitBranch, GraduationCap, LayoutDashboard, Menu, Settings,
  Sparkles, Users, X, Wand2,
} from 'lucide-react'
import { api } from '../lib/api'
import { cx } from './ui'

export const NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard },
  { to: '/predict', label: 'Predict Performance', icon: Wand2 },
  { to: '/students', label: 'Students', icon: Users },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/datasets', label: 'Dataset Management', icon: Database },
  { to: '/experiments', label: 'ML Experiments', icon: FlaskConical },
  { to: '/monitoring', label: 'Model Monitoring', icon: Activity },
  { to: '/pipeline', label: 'MLOps Pipeline', icon: GitBranch },
  { to: '/settings', label: 'Settings', icon: Settings },
]

function Logo() {
  return (
    <Link to="/" className="flex items-center gap-3 px-2">
      <span className="grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-primary to-secondary text-white shadow-[0_6px_18px_rgba(101,72,223,0.35)]">
        <GraduationCap size={22} />
      </span>
      <span className="leading-tight">
        <span className="block text-[17px] font-bold tracking-tight text-ink">
          EduPredict <span className="text-primary">AI</span>
        </span>
        <span className="block text-[11px] font-medium text-muted">Student Performance Intelligence</span>
      </span>
    </Link>
  )
}

function SidebarContent({ onNavigate, health }) {
  return (
    <div className="flex h-full flex-col">
      <div className="px-4 pb-6 pt-6">
        <Logo />
      </div>
      <p className="px-6 pb-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-muted">Workspace</p>
      <nav className="flex-1 space-y-1 overflow-y-auto px-3" aria-label="Main navigation">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            to={to}
            end={to === '/'}
            onClick={onNavigate}
            className={({ isActive }) =>
              cx(
                'group flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-all duration-150',
                isActive ? 'bg-lavender text-primary shadow-[inset_3px_0_0_var(--color-primary)]' : 'text-ink-2 hover:bg-canvas hover:text-ink',
              )
            }
          >
            {({ isActive }) => (
              <>
                <Icon size={19} className={cx('transition-colors', isActive ? 'text-primary' : 'text-muted group-hover:text-ink-2')} />
                {label}
              </>
            )}
          </NavLink>
        ))}
      </nav>
      <div className="m-4 rounded-2xl bg-gradient-to-br from-primary to-secondary p-4 text-white">
        <div className="flex items-center gap-2 text-sm font-semibold">
          <Sparkles size={16} /> Model status
        </div>
        <p className="mt-1.5 text-xs text-white/85">
          {health === null
            ? 'Checking backend…'
            : health?.model_loaded
              ? `${health.model_name} · v${health.model_version ?? 'local'} serving`
              : 'No model is being served'}
        </p>
        <Link to="/pipeline" onClick={onNavigate} className="mt-3 inline-flex rounded-lg bg-white/20 px-3 py-1.5 text-xs font-semibold hover:bg-white/30">
          View pipeline →
        </Link>
      </div>
    </div>
  )
}

export default function Layout() {
  const [open, setOpen] = useState(false)
  const [health, setHealth] = useState(null)
  const [online, setOnline] = useState(null)
  const location = useLocation()
  const current = NAV.find((n) => (n.to === '/' ? location.pathname === '/' : location.pathname.startsWith(n.to)))

  useEffect(() => {
    let alive = true
    const check = () =>
      api.health()
        .then((h) => alive && (setHealth(h), setOnline(true)))
        .catch(() => alive && (setHealth(undefined), setOnline(false)))
    check()
    const id = setInterval(check, 20000)
    return () => { alive = false; clearInterval(id) }
  }, [])

  useEffect(() => setOpen(false), [location.pathname])

  return (
    <div className="min-h-screen">
      {/* desktop sidebar */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-64 border-r border-line bg-white lg:block">
        <SidebarContent health={health} />
      </aside>

      {/* mobile drawer */}
      {open && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-ink/40 animate-fade-in" onClick={() => setOpen(false)} />
          <aside className="absolute inset-y-0 left-0 w-72 bg-white shadow-xl animate-slide-up">
            <button className="btn-ghost absolute right-3 top-6 !p-1.5" onClick={() => setOpen(false)} aria-label="Close menu">
              <X size={20} />
            </button>
            <SidebarContent health={health} onNavigate={() => setOpen(false)} />
          </aside>
        </div>
      )}

      <div className="lg:pl-64">
        <header className="sticky top-0 z-20 border-b border-line bg-white/80 backdrop-blur-md">
          <div className="flex h-16 items-center gap-3 px-4 sm:px-6 lg:px-8">
            <button className="btn-ghost !p-2 lg:hidden" onClick={() => setOpen(true)} aria-label="Open menu">
              <Menu size={20} />
            </button>
            <div className="min-w-0">
              <p className="text-[11px] font-medium text-muted">EduPredict AI</p>
              <p className="truncate text-sm font-semibold text-ink">{current?.label ?? 'Page'}</p>
            </div>
            <div className="ml-auto flex items-center gap-2 sm:gap-3">
              <span
                className={cx(
                  'hidden items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium sm:inline-flex',
                  online === false ? 'border-risk/30 bg-risk-soft text-risk-ink' : 'border-line bg-white text-ink-2',
                )}
                title={online === false ? 'Backend unreachable' : 'Backend reachable'}
              >
                <span className="relative flex h-2 w-2">
                  {online && <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-success opacity-60" />}
                  <span className={cx('relative inline-flex h-2 w-2 rounded-full', online === null ? 'bg-muted' : online ? 'bg-success' : 'bg-risk')} />
                </span>
                {online === null ? 'Connecting…' : online ? 'API online' : 'API offline'}
              </span>
              <Link to="/predict" className="btn-primary !px-3 sm:!px-4">
                <Wand2 size={16} /> <span className="hidden sm:inline">New prediction</span>
              </Link>
            </div>
          </div>
        </header>
        <main className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
          <Outlet context={{ health }} />
        </main>
      </div>
    </div>
  )
}
