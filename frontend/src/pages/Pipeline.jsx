import { useEffect, useRef, useState } from 'react'
import {
  BrainCircuit, ChevronRight, ClipboardCheck, Database, DatabaseZap, FileCode2, Filter, FlaskConical,
  GitBranch, Layers, PlayCircle, RefreshCw, Rocket, ScanSearch, ScrollText, Tag, Wrench,
} from 'lucide-react'
import { api, errorMessage } from '../lib/api'
import { useApi } from '../lib/hooks'
import { dateTime, duration, relative } from '../lib/format'
import { Badge, Card, CardHeader, ConfirmDialog, ErrorState, LoadingBlock, Modal, PageHeader, Spinner, StatusBadge, cx } from '../components/ui'
import { useToast } from '../components/Toast'

const ICONS = {
  ingest: Database, validate: ClipboardCheck, preprocess: Filter, featurize: Layers,
  train: BrainCircuit, evaluate: ScanSearch, register: Tag, deploy: Rocket,
}
const TOOL = {
  ingest: 'DVC stage', validate: 'DVC stage', preprocess: 'DVC stage', featurize: 'DVC + Feast',
  train: 'DVC + MLflow', evaluate: 'DVC + MLflow', register: 'MLflow Registry', deploy: 'FastAPI',
}

export default function Pipeline() {
  const toast = useToast()
  const [fast, setFast] = useState(false)
  const { data, error, loading, reload } = useApi(() => api.pipelineStatus(false), [fast], { interval: fast ? 2500 : 15000 })
  const [dvc, setDvc] = useState(null)
  const [checking, setChecking] = useState(false)
  const [confirm, setConfirm] = useState(null)
  const [log, setLog] = useState(null)

  const running = data?.run?.running || data?.overall === 'running'
  useEffect(() => { setFast(!!running) }, [running])

  const wasRunning = useRef(false)
  useEffect(() => {
    if (!data) return
    if (wasRunning.current && !data.run.running) {
      if (data.run.return_code === 0) toast.success('Pipeline finished', 'All stages up to date – model reloaded.')
      else toast.error('Pipeline failed', 'Open the logs of the failed stage for details.')
    }
    wasRunning.current = data.run.running
  }, [data, toast])

  const checkDvc = async () => {
    setChecking(true)
    try { setDvc((await api.pipelineStatus(true)).dvc) } catch (err) { toast.error('dvc status failed', errorMessage(err)) } finally { setChecking(false) }
  }

  const openLog = async (stage, name) => {
    setLog({ stage, name, text: null })
    try { const r = await api.pipelineLogs(stage); setLog({ stage, name, text: r.log }) } catch (err) { setLog({ stage, name, text: errorMessage(err) }) }
  }

  const stages = data?.stages || []
  const last = stages.filter((s) => s.finished_at).map((s) => s.finished_at).sort().pop()
  const total = stages.reduce((s, x) => s + (x.status === 'success' && x.key !== 'deploy' ? x.duration_seconds || 0 : 0), 0)

  return (
    <div>
      <PageHeader
        eyebrow="MLOps"
        title="MLOps Pipeline"
        subtitle="Data Ingestion → Validation → Preprocessing → Feature Engineering → Training → Evaluation → Registration → Deployment. Statuses come from the stages' own execution records."
        actions={<>
          <button className="btn-secondary" onClick={checkDvc} disabled={checking}>{checking ? <Spinner size={15} /> : <GitBranch size={15} />} Check DVC status</button>
          <button className="btn-secondary" onClick={() => reload()}><RefreshCw size={15} className={loading ? 'animate-spin' : ''} /> Refresh</button>
          <button className="btn-primary" disabled={running} onClick={() => setConfirm({ force: false })}>{running ? <Spinner size={15} className="!text-white" /> : <PlayCircle size={15} />} {running ? 'Running…' : 'Run pipeline'}</button>
        </>}
      />
      {error ? <Card><ErrorState message={error} onRetry={reload} /></Card> : !data ? <Card><LoadingBlock rows={6} /></Card> : (
        <>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
            <Card className="p-5"><p className="text-xs text-muted">Overall status</p><div className="mt-2"><StatusBadge status={data.overall === 'partial' ? 'never_run' : data.overall} /></div>{data.overall === 'partial' && <p className="mt-1 text-[11px] text-muted">Some stages not run yet</p>}</Card>
            <Card className="p-5"><p className="text-xs text-muted">Last stage execution</p><p className="mt-1 font-semibold">{last ? relative(last) : 'never'}</p><p className="text-[11px] text-muted">{last ? dateTime(last) : ''}</p></Card>
            <Card className="p-5"><p className="text-xs text-muted">Total execution time (last runs)</p><p className="mt-1 font-semibold">{total ? duration(total) : '—'}</p></Card>
            <Card className="p-5"><p className="text-xs text-muted">DVC reproducibility</p>
              {dvc ? (dvc.available ? (dvc.up_to_date ? <p className="mt-1 font-semibold text-success">Up to date</p> : <><p className="mt-1 font-semibold text-warning-ink">Changes detected</p><p className="text-[11px] text-muted">{dvc.changed_stages.join(', ')}</p></>) : <p className="mt-1 text-xs text-risk-ink">{dvc.error}</p>) : <p className="mt-1 text-xs text-muted">Click “Check DVC status”</p>}
            </Card>
          </div>

          {data.run?.started_at && (
            <Card className={cx('mt-4 flex flex-wrap items-center gap-3 p-4 text-sm', running ? 'border-primary/30 bg-lavender/50' : '')}>
              {running ? <Spinner /> : <ScrollText size={18} className="text-primary" />}
              <span>{running ? 'dvc repro is running…' : `Last run from the UI ${data.run.return_code === 0 ? 'succeeded' : 'failed'}`} · started {dateTime(data.run.started_at)}{data.run.finished_at && ` · finished ${dateTime(data.run.finished_at)}`}</span>
              <button className="btn-ghost ml-auto !py-1.5 text-xs" onClick={() => openLog('dvc_repro', 'dvc repro output')}><ScrollText size={14} /> View output</button>
            </Card>
          )}

          {/* flow */}
          <div className="mt-6 grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {stages.map((s, i) => {
              const Icon = ICONS[s.key]
              return (
                <div key={s.key} className="relative">
                  <Card className={cx('card-hover h-full p-4', s.status === 'failed' && 'border-risk/40', s.status === 'running' && 'border-primary/50 ring-4 ring-primary/10')}>
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-3">
                        <span className={cx('grid h-10 w-10 place-items-center rounded-xl', s.status === 'success' ? 'bg-success-soft text-success' : s.status === 'failed' ? 'bg-risk-soft text-risk-ink' : 'bg-lavender text-primary')}><Icon size={19} /></span>
                        <div>
                          <p className="text-[11px] font-semibold text-muted">STEP {i + 1}</p>
                          <p className="text-sm font-semibold text-ink">{s.name}</p>
                        </div>
                      </div>
                      <StatusBadge status={s.status} />
                    </div>
                    <dl className="mt-4 grid grid-cols-2 gap-y-2 text-xs">
                      <dt className="text-muted">Execution time</dt><dd className="text-right font-medium text-ink">{duration(s.duration_seconds)}</dd>
                      <dt className="text-muted">Last execution</dt><dd className="text-right font-medium text-ink" title={dateTime(s.finished_at || s.started_at)}>{s.started_at ? relative(s.finished_at || s.started_at) : 'never'}</dd>
                      <dt className="text-muted">Result</dt><dd className={cx('text-right font-medium', s.status === 'success' ? 'text-success' : s.status === 'failed' ? 'text-risk-ink' : 'text-muted')}>{s.status === 'success' ? 'Succeeded' : s.status === 'failed' ? 'Failed' : s.status === 'running' ? 'In progress' : 'Not executed'}</dd>
                      <dt className="text-muted">Tooling</dt><dd className="text-right text-ink-2">{TOOL[s.key]}</dd>
                    </dl>
                    {s.key === 'deploy' && s.model_source && <p className="mt-2 truncate text-[11px] text-muted" title={s.model_source}>{s.model_source}</p>}
                    {s.error && <p className="mt-2 line-clamp-2 text-[11px] text-risk-ink" title={s.error}>{s.error}</p>}
                    <button className="btn-ghost mt-3 w-full !py-1.5 text-xs" disabled={!s.log_available && s.key !== 'deploy'} onClick={() => openLog(s.key, s.name)}><ScrollText size={14} /> View logs</button>
                  </Card>
                  {i < stages.length - 1 && (i + 1) % 4 !== 0 && <ChevronRight size={18} className="absolute -right-3 top-1/2 z-10 hidden -translate-y-1/2 text-secondary xl:block" />}
                </div>
              )
            })}
          </div>

          {/* tooling */}
          <h2 className="mb-3 mt-8 text-lg font-semibold">MLOps tooling</h2>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
            {[
              { icon: GitBranch, title: 'Git & GitHub', text: 'Source code, params.yaml, dvc.yaml, dvc.lock and *.dvc pointers are version-controlled. Data and models are git-ignored.', cmd: 'git log --oneline' },
              { icon: DatabaseZap, title: 'DVC', text: 'Raw datasets are tracked with `dvc add`; dvc.yaml defines 7 reproducible stages with deps, params and outputs.', cmd: 'dvc repro  ·  dvc dag' },
              { icon: Database, title: 'Feast', text: 'Entity `student`, feature view `student_academic_features`. Training reads the offline store; the API reads the online (SQLite) store.', cmd: 'feast feature-views list' },
              { icon: FlaskConical, title: 'MLflow', text: 'Each training session logs nested runs per algorithm, metrics and artifacts; the best model is registered with alias “champion”.', cmd: 'mlflow ui --backend-store-uri sqlite:///mlflow.db' },
            ].map((t) => (
              <Card key={t.title} className="card-hover p-5">
                <span className="grid h-10 w-10 place-items-center rounded-xl bg-lavender text-primary"><t.icon size={19} /></span>
                <p className="mt-3 font-semibold">{t.title}</p>
                <p className="mt-1 text-xs leading-relaxed text-muted">{t.text}</p>
                <code className="mt-3 block truncate rounded-lg bg-canvas px-2.5 py-1.5 text-[11px] text-ink-2">{t.cmd}</code>
              </Card>
            ))}
          </div>
          <Card className="mt-4 flex items-center gap-3 p-4 text-xs text-muted">
            <Wrench size={16} className="text-primary" /> Command line equivalent: <code className="rounded bg-canvas px-2 py-1 text-ink-2">.venv\Scripts\dvc repro</code> – the dashboard updates automatically because every stage writes its own execution record.
            <Badge tone="neutral" icon={FileCode2} className="ml-auto">reports/pipeline_status.json</Badge>
          </Card>
        </>
      )}

      <ConfirmDialog
        open={!!confirm}
        title="Run the MLOps pipeline?"
        message="This runs `dvc repro`: only stages whose code, data or parameters changed are executed. Retraining logs a new MLflow run and, if registration runs, a new model version that the API will serve. Continue?"
        confirmLabel="Run pipeline"
        onCancel={() => setConfirm(null)}
        onConfirm={async () => {
          try { await api.runPipeline(false); toast.info('Pipeline started', 'Live status updates every few seconds.'); setConfirm(null); setFast(true); reload({ silent: true }) } catch (err) { toast.error('Could not start pipeline', errorMessage(err)) }
        }}
      />
      <Modal open={!!log} onClose={() => setLog(null)} title={`Logs – ${log?.name ?? ''}`} wide>
        {log?.text == null ? <LoadingBlock rows={8} /> : <pre className="max-h-[60vh] overflow-auto whitespace-pre-wrap rounded-xl bg-ink p-4 font-mono text-[11px] leading-relaxed text-lavender">{log.text}</pre>}
      </Modal>
    </div>
  )
}
