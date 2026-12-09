import axios from 'axios'

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

const client = axios.create({ baseURL: API_BASE_URL, timeout: 60000 })

/** Turn any axios error into a readable message (FastAPI `detail` / validation errors). */
export function errorMessage(err) {
  if (!err) return 'Unknown error'
  if (err.code === 'ERR_NETWORK') return `Cannot reach the API at ${API_BASE_URL}. Is the backend running?`
  if (err.code === 'ECONNABORTED') return 'The request timed out.'
  const data = err.response?.data
  if (data?.errors?.length) return data.errors.map((e) => `${e.field || 'input'}: ${e.message}`).join(' · ')
  if (typeof data?.detail === 'string') return data.detail
  return err.message || 'Request failed'
}

const get = (url, params) => client.get(url, { params }).then((r) => r.data)
const post = (url, body, config) => client.post(url, body, config).then((r) => r.data)
const del = (url, params) => client.delete(url, { params }).then((r) => r.data)

export const api = {
  health: () => get('/health'),
  predict: (payload) => post('/predict', payload),
  predictFromFeatureStore: (studentId) => post(`/predict/student/${encodeURIComponent(studentId)}`),
  onlineFeatures: (studentId) => get(`/features/${encodeURIComponent(studentId)}`),
  predictions: (params) => get('/predictions', params),
  prediction: (id) => get(`/predictions/${id}`),
  clearPredictions: () => del('/predictions', { confirm: true }),
  students: (params) => get('/students', params),
  student: (id) => get(`/students/${encodeURIComponent(id)}`),
  addStudent: (payload) => post('/students', payload),
  deleteStudent: (id) => del(`/students/${encodeURIComponent(id)}`),
  analytics: (params) => get('/analytics', params),
  modelMetrics: () => get('/model/metrics'),
  modelInfo: () => get('/model/info'),
  reloadModel: () => post('/model/reload'),
  experiments: () => get('/experiments'),
  monitoring: () => get('/monitoring'),
  pipelineStatus: (checkDvc = false) => get('/pipeline/status', { check_dvc: checkDvc }),
  pipelineLogs: (stage) => get(`/pipeline/logs/${stage}`),
  runPipeline: (force = false) => post('/pipeline/run', null, { params: { force } }),
  datasets: () => get('/datasets'),
  dataset: (id) => get(`/datasets/${id}`),
  uploadDataset: (file, onProgress) => {
    const form = new FormData()
    form.append('file', file)
    return post('/datasets/upload', form, {
      onUploadProgress: (e) => onProgress?.(e.total ? Math.round((e.loaded / e.total) * 100) : 0),
    })
  },
  activateDataset: (id) => post(`/datasets/${id}/activate`),
  activateBuiltin: (source) => post('/datasets/activate-builtin', { source }),
  batchPredict: (id) => post(`/datasets/${id}/batch-predict`),
  deleteDataset: (id) => del(`/datasets/${id}`),
  settings: () => get('/settings'),
}
