import { useEffect, useId, useRef, useState } from 'react'
import { AlertTriangle, CheckCircle2, CircleHelp, Inbox, Loader2, RefreshCw, ShieldAlert, X, XCircle } from 'lucide-react'

export function cx(...c) {
  return c.filter(Boolean).join(' ')
}

export function PageHeader({ title, subtitle, actions, eyebrow }) {
  return (
    <div className="mb-6 flex flex-col gap-4 2xl:flex-row 2xl:items-end 2xl:justify-between animate-fade-in">
      <div>
        {eyebrow && <p className="mb-1 text-xs font-semibold uppercase tracking-[0.14em] text-primary">{eyebrow}</p>}
        <h1 className="text-2xl font-bold tracking-tight text-ink sm:text-[28px]">{title}</h1>
        {subtitle && <p className="mt-1.5 max-w-2xl text-sm text-muted">{subtitle}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

export function Card({ className, children, ...rest }) {
  return (
    <div className={cx('card', className)} {...rest}>
      {children}
    </div>
  )
}

export function CardHeader({ title, subtitle, icon: Icon, action }) {
  return (
    <div className="flex items-start justify-between gap-3 px-5 pt-5">
      <div className="flex items-start gap-3">
        {Icon && (
          <span className="mt-0.5 grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-lavender text-primary">
            <Icon size={18} />
          </span>
        )}
        <div>
          <h3 className="text-[15px] font-semibold text-ink">{title}</h3>
          {subtitle && <p className="mt-0.5 text-xs text-muted">{subtitle}</p>}
        </div>
      </div>
      {action}
    </div>
  )
}

const TONES = {
  success: 'bg-success-soft text-success',
  risk: 'bg-risk-soft text-risk-ink',
  warning: 'bg-warning-soft text-warning-ink',
  primary: 'bg-lavender text-primary',
  neutral: 'bg-slate-100 text-ink-2',
}

export function Badge({ tone = 'neutral', icon: Icon, children, className }) {
  return (
    <span className={cx('inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold', TONES[tone], className)}>
      {Icon && <Icon size={13} strokeWidth={2.5} />}
      {children}
    </span>
  )
}

export function ResultBadge({ result }) {
  if (!result) return <Badge tone="neutral">Not predicted</Badge>
  return result === 'Pass' ? (
    <Badge tone="success" icon={CheckCircle2}>PASS</Badge>
  ) : (
    <Badge tone="risk" icon={ShieldAlert}>AT RISK</Badge>
  )
}

export function StatusBadge({ status }) {
  const map = {
    success: ['success', CheckCircle2, 'Success'],
    failed: ['risk', XCircle, 'Failed'],
    running: ['primary', Loader2, 'Running'],
    never_run: ['neutral', CircleHelp, 'Not run yet'],
  }
  const [tone, Icon, label] = map[status] || map.never_run
  return (
    <span className={cx('inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-semibold', TONES[tone])}>
      <Icon size={13} strokeWidth={2.5} className={status === 'running' ? 'animate-spin' : ''} />
      {label}
    </span>
  )
}

export function InfoTip({ text }) {
  const id = useId()
  return (
    <span className="group relative inline-flex">
      <button type="button" aria-describedby={id} className="text-muted hover:text-primary" tabIndex={0}>
        <CircleHelp size={14} />
      </button>
      <span
        id={id}
        role="tooltip"
        className="pointer-events-none absolute bottom-full left-1/2 z-30 mb-2 w-60 -translate-x-1/2 rounded-lg bg-ink px-3 py-2 text-xs font-normal leading-relaxed text-white opacity-0 shadow-lg transition-opacity group-hover:opacity-100 group-focus-within:opacity-100"
      >
        {text}
      </span>
    </span>
  )
}

export function Skeleton({ className }) {
  return <div className={cx('skeleton', className)} />
}

export function Spinner({ size = 18, className }) {
  return <Loader2 size={size} className={cx('animate-spin text-primary', className)} />
}

export function LoadingBlock({ label = 'Loading…', rows = 3 }) {
  return (
    <div className="space-y-3 p-5" aria-busy="true" aria-label={label}>
      {Array.from({ length: rows }).map((_, i) => (
        <Skeleton key={i} className={cx('h-4', i % 2 ? 'w-2/3' : 'w-full')} />
      ))}
    </div>
  )
}

export function EmptyState({ icon: Icon = Inbox, title, description, action, compact }) {
  return (
    <div className={cx('flex flex-col items-center justify-center text-center', compact ? 'px-4 py-8' : 'px-6 py-14')}>
      <span className="mb-3 grid h-12 w-12 place-items-center rounded-2xl bg-lavender text-primary">
        <Icon size={22} />
      </span>
      <p className="text-sm font-semibold text-ink">{title}</p>
      {description && <p className="mt-1 max-w-sm text-xs leading-relaxed text-muted">{description}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function ErrorState({ message, onRetry }) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-10 text-center" role="alert">
      <span className="mb-3 grid h-12 w-12 place-items-center rounded-2xl bg-risk-soft text-risk-ink">
        <AlertTriangle size={22} />
      </span>
      <p className="text-sm font-semibold text-ink">Something went wrong</p>
      <p className="mt-1 max-w-md text-xs text-muted">{message}</p>
      {onRetry && (
        <button className="btn-secondary mt-4" onClick={() => onRetry()}>
          <RefreshCw size={15} /> Try again
        </button>
      )}
    </div>
  )
}

export function Modal({ open, onClose, title, children, footer, wide }) {
  const ref = useRef(null)
  useEffect(() => {
    if (!open) return undefined
    const onKey = (e) => e.key === 'Escape' && onClose?.()
    document.addEventListener('keydown', onKey)
    ref.current?.focus()
    return () => document.removeEventListener('keydown', onKey)
  }, [open, onClose])
  if (!open) return null
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="absolute inset-0 bg-ink/40 backdrop-blur-[2px] animate-fade-in" onClick={onClose} />
      <div
        ref={ref}
        tabIndex={-1}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className={cx('card relative max-h-[88vh] w-full overflow-hidden outline-none animate-slide-up flex flex-col', wide ? 'max-w-4xl' : 'max-w-lg')}
      >
        <div className="flex items-center justify-between border-b border-line px-5 py-4">
          <h2 className="text-base font-semibold">{title}</h2>
          <button className="btn-ghost !p-1.5" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>
        <div className="overflow-y-auto px-5 py-4">{children}</div>
        {footer && <div className="flex justify-end gap-2 border-t border-line bg-canvas/60 px-5 py-3">{footer}</div>}
      </div>
    </div>
  )
}

export function ConfirmDialog({ open, title, message, confirmLabel = 'Confirm', danger, onConfirm, onCancel }) {
  const [busy, setBusy] = useState(false)
  return (
    <Modal
      open={open}
      onClose={busy ? undefined : onCancel}
      title={title}
      footer={
        <>
          <button className="btn-secondary" onClick={onCancel} disabled={busy}>Cancel</button>
          <button
            className={danger ? 'btn-danger' : 'btn-primary'}
            disabled={busy}
            onClick={async () => {
              setBusy(true)
              try { await onConfirm() } finally { setBusy(false) }
            }}
          >
            {busy && <Loader2 size={15} className="animate-spin" />} {confirmLabel}
          </button>
        </>
      }
    >
      <p className="text-sm leading-relaxed text-ink-2">{message}</p>
    </Modal>
  )
}

export function ChartTooltip({ active, payload, label, formatter, labelFormatter }) {
  if (!active || !payload?.length) return null
  return (
    <div className="rounded-xl border border-line bg-white px-3 py-2 text-xs shadow-[var(--shadow-lift)]">
      {label !== undefined && <p className="mb-1 font-semibold text-ink">{labelFormatter ? labelFormatter(label, payload) : label}</p>}
      {payload.map((p) => (
        <div key={p.dataKey || p.name} className="flex items-center gap-2 py-0.5 text-ink-2">
          <span className="h-2.5 w-2.5 rounded-full" style={{ background: p.color || p.payload?.fill }} />
          <span>{p.name}</span>
          <span className="ml-auto pl-3 font-semibold text-ink">{formatter ? formatter(p.value, p) : p.value}</span>
        </div>
      ))}
    </div>
  )
}

export function Legend({ items }) {
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-ink-2">
      {items.map((i) => (
        <span key={i.label} className="inline-flex items-center gap-1.5">
          <span className={cx('inline-block h-2.5 w-2.5', i.shape === 'diamond' ? 'rotate-45 rounded-[2px]' : 'rounded-full')} style={{ background: i.color }} />
          {i.label}
        </span>
      ))}
    </div>
  )
}

export function Progress({ value, tone = 'primary' }) {
  const colors = { primary: 'bg-primary', success: 'bg-success', risk: 'bg-risk', warning: 'bg-warning' }
  return (
    <div className="h-2 w-full overflow-hidden rounded-full bg-lavender">
      <div className={cx('h-full rounded-full transition-all duration-500', colors[tone])} style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
    </div>
  )
}
