import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  AlertTriangle, Award, BrainCircuit, CalendarDays, CheckCircle2, Download, Gauge, RefreshCw, ShieldAlert,
  TrendingDown, TrendingUp, UserCheck, Users, Wand2,
} from 'lucide-react'
import { api } from '../lib/api'
import { useApi } from '../lib/hooks'
import { downloadCsv, pct } from '../lib/format'
import { Card, CardHeader, EmptyState, ErrorState, PageHeader, Skeleton, cx } from '../components/ui'
import { AttendanceScatter, FeatureImportanceBar, MonthlyLine, PassRiskBar, PerformanceDonut } from '../components/charts'
import PredictionsTable from '../components/PredictionsTable'
import PredictionDetail from '../components/PredictionDetail'
import { useToast } from '../components/Toast'

function Trend({ trend, invert }) {
  if (!trend) return <span className="text-[11px] text-muted">No prior period to compare</span>
  const up = trend.change > 0
  const good = invert ? !up : up
  const Icon = up ? TrendingUp : TrendingDown
  if (trend.change === 0) return <span className="text-[11px] text-muted">No change vs. last month</span>
  return (
    <span className={cx('inline-flex items-center gap-1 text-[11px] font-semibold', good ? 'text-success' : 'text-risk-ink')}>
      <Icon size={13} /> {up ? '+' : ''}{trend.change}{trend.change_pct != null && ` (${up ? '+' : ''}${trend.change_pct}%)`} vs. last month
    </span>
  )
}

export function StatCard({ icon: Icon, label, value, description, trend, tone = 'primary', invert, delay = 0 }) {
  const tones = {
    primary: 'bg-lavender text-primary', success: 'bg-success-soft text-success',
    risk: 'bg-risk-soft text-risk-ink', warning: 'bg-warning-soft text-warning-ink',
  }
  return (
    <Card className="card-hover p-5 animate-slide-up" style={{ animationDelay: `${delay}ms` }}>
      <div className="flex items-start justify-between">
        <p className="text-sm font-medium text-ink-2">{label}</p>
        <span className={cx('grid h-10 w-10 place-items-center rounded-xl', tones[tone])}>
          <Icon size={19} />
        </span>
      </div>
      <p className="mt-2 text-[28px] font-bold leading-none tracking-tight text-ink">{value}</p>
      <p className="mt-2 text-xs text-muted">{description}</p>
      {trend !== undefined && <div className="mt-2">{<Trend trend={trend} invert={invert} />}</div>}
    </Card>
  )
}

export default function Dashboard() {
  const toast = useToast()
  const [filters, setFilters] = useState({ start_date: '', end_date: '', academic_year: '' })
  const [viewId, setViewId] = useState(null)
  const params = Object.fromEntries(Object.entries(filters).filter(([, v]) => v))
  const { data, error, loading, reload } = useApi(() => api.analytics(params), [JSON.stringify(params)])

  const k = data?.kpis
  const trends = k?.trends || {}

  const exportReport = () => {
    if (!data?.recent_predictions?.length) {
      toast.warning('Nothing to export', 'There are no predictions for the selected filters.')
      return
    }
    downloadCsv(`edupredict-report-${new Date().toISOString().slice(0, 10)}.csv`, data.recent_predictions.map((r) => ({
      prediction_id: r.id, student_id: r.student_id, student_name: r.student_name,
      study_hours_per_week: r.study_hours_per_week, attendance_pct: r.attendance_pct, previous_marks: r.previous_marks,
      predicted_result: r.predicted_result, confidence: r.confidence, probability_at_risk: r.probability_at_risk,
      risk_level: r.risk_level, created_at: r.created_at,
    })))
    toast.success('Report exported', `${data.recent_predictions.length} predictions saved as CSV.`)
  }

  return (
    <div>
      <PageHeader
        eyebrow="Dashboard"
        title="Student Performance Overview"
        subtitle="Monitor academic progress and predict student outcomes using machine learning."
        actions={
          <>
            <div className="flex items-center gap-1.5 rounded-xl border border-line bg-white px-2.5 py-1">
              <CalendarDays size={15} className="text-muted" />
              <input type="date" aria-label="From date" className="bg-transparent py-1 text-xs text-ink-2 outline-none" value={filters.start_date} max={filters.end_date || undefined} onChange={(e) => setFilters({ ...filters, start_date: e.target.value })} />
              <span className="text-muted">–</span>
              <input type="date" aria-label="To date" className="bg-transparent py-1 text-xs text-ink-2 outline-none" value={filters.end_date} min={filters.start_date || undefined} onChange={(e) => setFilters({ ...filters, end_date: e.target.value })} />
            </div>
            <select className="input !w-auto !py-2 text-xs" aria-label="Academic year" value={filters.academic_year} onChange={(e) => setFilters({ ...filters, academic_year: e.target.value })}>
              <option value="">All academic years</option>
              {(data?.academic_years || []).map((y) => <option key={y} value={y}>AY {y}</option>)}
            </select>
            <button className="btn-secondary !py-2" onClick={() => reload().then((r) => r && toast.info('Dashboard refreshed'))} aria-label="Refresh">
              <RefreshCw size={15} className={loading ? 'animate-spin' : ''} /> Refresh
            </button>
            <button className="btn-primary !py-2" onClick={exportReport}>
              <Download size={15} /> Export report
            </button>
          </>
        }
      />

      {error ? (
        <Card><ErrorState message={error} onRetry={reload} /></Card>
      ) : (
        <>
          {/* KPI cards */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-6">
            {loading && !data ? (
              Array.from({ length: 6 }).map((_, i) => <Card key={i} className="p-5"><Skeleton className="h-4 w-24" /><Skeleton className="mt-4 h-8 w-20" /><Skeleton className="mt-3 h-3 w-32" /></Card>)
            ) : (
              <>
                <StatCard icon={Users} label="Total Students" value={k.total_students} description="Registered student records" delay={0} />
                <StatCard icon={UserCheck} label="Students Predicted" value={k.students_predicted} description="Students with at least one prediction" trend={trends.students_predicted ?? null} delay={40} />
                <StatCard icon={CheckCircle2} tone="success" label="Predicted Pass" value={k.predicted_pass} description="Latest prediction is PASS" trend={trends.predicted_pass ?? null} delay={80} />
                <StatCard icon={ShieldAlert} tone="risk" label="Students At Risk" value={k.at_risk} description="Latest prediction is AT RISK" trend={trends.at_risk ?? null} invert delay={120} />
                <StatCard icon={Gauge} tone="primary" label="Model Accuracy" value={k.model_accuracy != null ? pct(k.model_accuracy) : 'Not evaluated'} description={k.model_accuracy != null ? `Held-out test split · F1 (At Risk) ${pct(k.model_f1)}` : 'Run the pipeline to evaluate the model'} delay={160} />
                <StatCard icon={Award} tone="warning" label="Average Student Score" value={k.average_score != null ? `${k.average_score}%` : '—'} description={k.average_score_basis || 'No student marks recorded yet'} trend={trends.average_score ?? null} delay={200} />
              </>
            )}
          </div>

          {data && !data.model_ready && (
            <Card className="mt-4 flex items-center gap-3 border-warning/40 bg-warning-soft p-4 text-sm text-warning-ink">
              <AlertTriangle size={18} /> No model is currently being served – predictions are disabled until the pipeline has trained and registered one.
              <Link to="/pipeline" className="ml-auto font-semibold underline">Open pipeline</Link>
            </Card>
          )}

          {/* charts */}
          <div className="mt-6 grid grid-cols-1 gap-4 xl:grid-cols-3">
            <PerformanceDonut data={data?.charts.performance_distribution} />
            <div className="xl:col-span-2"><MonthlyLine data={data?.charts.monthly_performance} /></div>
            <PassRiskBar data={data?.charts.pass_vs_risk_by_attendance} />
            <FeatureImportanceBar data={data?.charts.feature_importance} />
            <AttendanceScatter data={data?.charts.attendance_vs_performance} />
          </div>

          {/* table */}
          <div className="mt-6">
            <PredictionsTable
              rows={data?.recent_predictions}
              onView={(r) => setViewId(r.id)}
              emptyAction={<Link to="/predict" className="btn-primary"><Wand2 size={15} /> Make a prediction</Link>}
            />
          </div>

          {/* insights */}
          <h2 className="mb-3 mt-8 text-lg font-semibold">Academic Insights</h2>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <Card>
              <CardHeader icon={AlertTriangle} title="Students requiring attention" subtitle="Highest at-risk probability (latest prediction)" />
              {data?.insights.students_requiring_attention.length ? (
                <ul className="divide-y divide-line px-5 pb-3 pt-2">
                  {data.insights.students_requiring_attention.map((s) => (
                    <li key={s.student_id} className="flex items-center gap-3 py-3">
                      <span className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-risk-soft text-xs font-bold text-risk-ink">
                        {s.student_name.split(' ').map((p) => p[0]).slice(0, 2).join('').toUpperCase()}
                      </span>
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm font-medium text-ink">{s.student_name}</p>
                        <p className="truncate text-[11px] text-muted">{s.reasons.length ? s.reasons.join(' · ') : s.student_id}</p>
                      </div>
                      <span className="text-sm font-semibold text-risk-ink">{(s.probability_at_risk * 100).toFixed(0)}%</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <EmptyState compact icon={CheckCircle2} title="No at-risk students" description="Students predicted AT RISK will be listed here." />
              )}
            </Card>
            <Card>
              <CardHeader icon={TrendingUp} title="Performance improvement trends" subtitle="Students assessed more than once" />
              {data?.insights.improvement_trends.length ? (
                <ul className="divide-y divide-line px-5 pb-3 pt-2">
                  {data.insights.improvement_trends.map((s) => {
                    const better = s.change < 0
                    return (
                      <li key={s.student_id} className="flex items-center gap-3 py-3">
                        <div className="min-w-0 flex-1">
                          <p className="truncate text-sm font-medium text-ink">{s.student_name}</p>
                          <p className="text-[11px] text-muted">{s.assessments} assessments · {s.first_result} → {s.latest_result}</p>
                        </div>
                        <span className={cx('inline-flex items-center gap-1 text-xs font-semibold', better ? 'text-success' : s.change > 0 ? 'text-risk-ink' : 'text-muted')}>
                          {better ? <TrendingDown size={14} /> : <TrendingUp size={14} />}
                          risk {s.change > 0 ? '+' : ''}{(s.change * 100).toFixed(0)} pts
                        </span>
                      </li>
                    )
                  })}
                </ul>
              ) : (
                <EmptyState compact icon={TrendingUp} title="No repeat assessments yet" description="Predict the same student ID again later to track improvement." />
              )}
            </Card>
            <Card>
              <CardHeader icon={BrainCircuit} title="Important model insights" subtitle="From training metadata and evaluation" />
              {data?.insights.model_insights.length ? (
                <ul className="space-y-3 px-5 pb-5 pt-3">
                  {data.insights.model_insights.map((m) => (
                    <li key={m} className="flex gap-2.5 text-sm leading-relaxed text-ink-2">
                      <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-primary" />
                      {m}
                    </li>
                  ))}
                </ul>
              ) : (
                <EmptyState compact icon={BrainCircuit} title="No model insights" description="Train a model through the MLOps pipeline first." />
              )}
            </Card>
          </div>
        </>
      )}
      <PredictionDetail predictionId={viewId} onClose={() => setViewId(null)} />
    </div>
  )
}
