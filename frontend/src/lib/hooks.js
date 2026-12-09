import { useCallback, useEffect, useRef, useState } from 'react'
import { errorMessage } from './api'

/** Fetch data with loading / error state. `deps` re-run the request. */
export function useApi(fn, deps = [], { interval } = {}) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(true)
  const fnRef = useRef(fn)
  fnRef.current = fn

  const load = useCallback(async ({ silent = false } = {}) => {
    if (!silent) setLoading(true)
    try {
      const res = await fnRef.current()
      setData(res)
      setError(null)
      return res
    } catch (err) {
      setError(errorMessage(err))
      return null
    } finally {
      if (!silent) setLoading(false)
    }
  }, [])

  useEffect(() => {
    load()
    if (!interval) return undefined
    const id = setInterval(() => load({ silent: true }), interval)
    return () => clearInterval(id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)

  return { data, error, loading, reload: load, setData }
}
