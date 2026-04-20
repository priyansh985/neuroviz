import { useState, useEffect } from 'react'
import { useStore } from '../../store'

const API = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

interface Steer {
  layer_idx: number
  neuron_idx: number
  delta: number
  mode: 'add' | 'set' | 'scale'
}

export default function ActivationSteering() {
  const { currentSnapshot, modelInfo, selectedLayer } = useStore()
  const [steers, setSteers] = useState<Steer[]>([])
  const [layerIdx, setLayerIdx] = useState(0)
  const [neuronIdx, setNeuronIdx] = useState(0)
  const [delta, setDelta] = useState(5.0)
  const [mode, setMode] = useState<Steer['mode']>('add')
  const [status, setStatus] = useState('')

  // Sync selected layer from heatmap click
  useEffect(() => {
    setLayerIdx(selectedLayer)
  }, [selectedLayer])

  const fetchSteers = async () => {
    try {
      const r = await fetch(`${API}/steer`)
      const d = await r.json()
      setSteers(d.steers ?? [])
    } catch {}
  }

  useEffect(() => { fetchSteers() }, [])

  const addSteer = async () => {
    const res = await fetch(`${API}/steer`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ layer_idx: layerIdx, neuron_idx: neuronIdx, delta, mode }),
    })
    const d = await res.json()
    setStatus(`Active steers: ${d.active}`)
    fetchSteers()
  }

  const removeSteer = async (s: Steer) => {
    await fetch(`${API}/steer`, {
      method: 'DELETE',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ layer_idx: s.layer_idx, neuron_idx: s.neuron_idx }),
    })
    fetchSteers()
  }

  const clearAll = async () => {
    await fetch(`${API}/steer/all`, { method: 'DELETE' })
    setSteers([])
    setStatus('All steers cleared')
  }

  // Suggest top neurons from current layer
  const topNeurons = currentSnapshot?.layers[selectedLayer]?.mlp_top_k_indices?.slice(0, 8) ?? []

  return (
    <div className="panel">
      <div className="flex items-center justify-between mb-1">
        <h3 className="panel-title">Activation steering</h3>
        {steers.length > 0 && (
          <button className="btn-danger-sm" onClick={clearAll}>
            Clear all
          </button>
        )}
      </div>
      <p className="panel-subtitle">
        Inject a value into any neuron — affects the next generation run
      </p>

      {!modelInfo ? (
        <div className="empty-state">Load a model to use steering</div>
      ) : (
        <>
          {/* Input grid */}
          <div className="steer-grid">
            <div className="steer-field">
              <label className="steer-label">Layer</label>
              <input
                type="number"
                className="input-sm"
                min={0}
                max={(modelInfo.num_layers ?? 32) - 1}
                value={layerIdx}
                onChange={(e) => setLayerIdx(Number(e.target.value))}
              />
            </div>
            <div className="steer-field">
              <label className="steer-label">Neuron #</label>
              <input
                type="number"
                className="input-sm"
                min={0}
                max={(modelInfo.hidden_size ?? 4096) - 1}
                value={neuronIdx}
                onChange={(e) => setNeuronIdx(Number(e.target.value))}
              />
            </div>
            <div className="steer-field">
              <label className="steer-label">Delta</label>
              <input
                type="number"
                className="input-sm"
                step={0.5}
                value={delta}
                onChange={(e) => setDelta(Number(e.target.value))}
              />
            </div>
            <div className="steer-field">
              <label className="steer-label">Mode</label>
              <select
                className="select-sm"
                value={mode}
                onChange={(e) => setMode(e.target.value as Steer['mode'])}
              >
                <option value="add">Add</option>
                <option value="set">Set</option>
                <option value="scale">Scale</option>
              </select>
            </div>
          </div>

          {/* Suggested neurons from current layer */}
          {topNeurons.length > 0 && (
            <div className="mt-2">
              <p className="steer-label mb-1">
                Top active neurons in L{selectedLayer} (click to select)
              </p>
              <div className="flex flex-wrap gap-1">
                {topNeurons.map((ni) => (
                  <button
                    key={ni}
                    className={`neuron-tag cursor-pointer hover:border-accent ${
                      ni === neuronIdx ? 'border-accent text-accent-2' : ''
                    }`}
                    onClick={() => {
                      setLayerIdx(selectedLayer)
                      setNeuronIdx(ni)
                    }}
                  >
                    #{ni}
                  </button>
                ))}
              </div>
            </div>
          )}

          <button className="btn-primary w-full mt-3" onClick={addSteer}>
            + Add steer
          </button>

          {status && (
            <p className="text-xs text-text-muted mt-1">{status}</p>
          )}

          {/* Active steers list */}
          {steers.length > 0 && (
            <div className="mt-3">
              <p className="steer-label mb-1">Active steers</p>
              <div className="flex flex-col gap-1">
                {steers.map((s, i) => (
                  <div key={i} className="steer-row">
                    <span className="font-mono text-xs text-accent-2">
                      L{s.layer_idx}·N{s.neuron_idx}
                    </span>
                    <span className="text-xs text-text-muted">
                      {s.mode} {s.delta > 0 ? '+' : ''}{s.delta}
                    </span>
                    <button
                      className="steer-remove"
                      onClick={() => removeSteer(s)}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
