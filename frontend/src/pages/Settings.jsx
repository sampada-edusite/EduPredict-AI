import { useState } from 'react'
import { Cog, Database, HeartPulse, Server, SlidersHorizontal, Trash2 } from 'lucide-react'
import { api, API_BASE_URL, errorMessage } from '../lib/api'
import { useApi } from '../lib/hooks'
import { Badge, Card, CardHeader, ConfirmDialog, ErrorState, LoadingBlock, PageHeader } from '../components/ui'
import { useToast } from '../components/Toast'

function Row({ label, children }) {
  return (
    <div className="flex flex-col gap-1 border-b border-line py-3 last:border-0 sm:flex-row sm:items-center">
      <span className="w-56 shrink-0 text-sm text-muted">{label}</span>
      <span className="min-w-0 break-all text-sm text-ink">{children}</span>
    </div>
  )
}

export default function Settings() {
  const toast = useToast()
  const settings = useApi(() => api.settings(), [])
  const health = useApi(() => api.health(), [])
  const [confirm, setConfirm] = useState(false)
  const s = settings.data

  return (
    <div>
      <PageHeader eyebrow="Configuration" title="Settings" subtitle="Runtime configuration (from environment variables and params.yaml) and data maintenance." />
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Card>
          <CardHeader icon={HeartPulse} title="System health" subtitle="GET /health" />
          <div className="px-5 pb-4 pt-2">
            {health.error ? <ErrorState message={health.error} onRetry={health.reload} /> : !health.data ? <LoadingBlock /> : (
              <>
                <Row label="API base URL">{API_BASE_URL}</Row>
                <Row label="Overall"><Badge tone={health.data.status === 'ok' ? 'success' : 'warning'}>{health.data.status}</Badge></Row>
                <Row label="Database"><Badge tone={health.data.database === 'ok' ? 'success' : 'risk'}>{health.data.database}</Badge></Row>
                <Row label="Model">{health.data.model_loaded ? `${health.data.model_name} · v${health.data.model_version ?? 'local'}` : health.data.model_error}</Row>
                <Row label="Feature store">{health.data.feature_store}</Row>
              </>
            )}
          </div>
        </Card>
        <Card>
          <CardHeader icon={Server} title="Backend configuration" subtitle="Set in backend/.env" />
          <div className="px-5 pb-4 pt-2">
            {settings.error ? <ErrorState message={settings.error} onRetry={settings.reload} /> : !s ? <LoadingBlock /> : (
              <>
                <Row label="SQLite database">{s.database_path}</Row>
                <Row label="Model source">{s.model_source}</Row>
                <Row label="MLflow tracking URI">{s.mlflow_tracking_uri}</Row>
                <Row label="MLflow UI">{s.mlflow_ui_url}</Row>
                <Row label="CORS origins">{s.cors_origins.join(', ')}</Row>
                <Row label="Max upload size">{s.max_upload_mb} MB</Row>
                <Row label="Feast online writes">{String(s.feast_online_writes)}</Row>
                <Row label="Run pipeline from UI">{String(s.pipeline_run_enabled)}</Row>
              </>
            )}
          </div>
        </Card>
        <Card>
          <CardHeader icon={SlidersHorizontal} title="Pipeline parameters" subtitle="params.yaml – tracked by DVC" />
          <div className="p-5">
            {!s ? <LoadingBlock /> : <pre className="overflow-auto rounded-xl bg-canvas p-4 font-mono text-xs leading-relaxed text-ink-2">{JSON.stringify(s.params, null, 2)}</pre>}
          </div>
        </Card>
        <Card>
          <CardHeader icon={Database} title="Data maintenance" subtitle="Irreversible actions ask for confirmation" />
          <div className="space-y-4 p-5">
            <div className="flex flex-col gap-3 rounded-xl border border-risk/30 p-4 sm:flex-row sm:items-center">
              <div className="flex-1">
                <p className="text-sm font-semibold text-ink">Clear prediction history</p>
                <p className="text-xs text-muted">Deletes all stored predictions. Student records are kept.</p>
              </div>
              <button className="btn-danger" onClick={() => setConfirm(true)}><Trash2 size={15} /> Clear history</button>
            </div>
            <div className="flex items-start gap-3 rounded-xl bg-canvas p-4 text-xs text-muted">
              <Cog size={16} className="mt-0.5 text-primary" />
              <p>Frontend configuration lives in <code>frontend/.env</code> (<code>VITE_API_BASE_URL</code>). Restart <code>npm run dev</code> after changing it.</p>
            </div>
          </div>
        </Card>
      </div>
      <ConfirmDialog open={confirm} danger title="Clear all predictions?" confirmLabel="Delete all predictions"
        message="This permanently deletes the entire prediction history used by the dashboard, analytics and monitoring. This cannot be undone."
        onCancel={() => setConfirm(false)}
        onConfirm={async () => {
          try { const r = await api.clearPredictions(); toast.success('History cleared', `${r.deleted} predictions deleted`); setConfirm(false) } catch (err) { toast.error('Failed', errorMessage(err)) }
        }} />
    </div>
  )
}
