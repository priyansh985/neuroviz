import { useStore } from '../../store'

export default function LayerInspector() {
  const { currentSnapshot, selectedLayer, modelInfo, snapshots } = useStore()

  if (!currentSnapshot || !modelInfo) return null

  const layer = currentSnapshot.layers[selectedLayer]
  const step = currentSnapshot.step

  const topNeurons = layer?.mlp_top_k_indices
    ?.slice(0, 5)
    .map((idx, i) => ({
      idx,
      val: layer.mlp_top_k_values?.[i]?.toFixed(3) ?? '—',
    })) ?? []

  const attnEntropy = (() => {
    const w = layer?.attn_weights_mean
    if (!w || w.length === 0) return null
    const sum = w.reduce((a, b) => a + b, 0) || 1
    const probs = w.map((v) => v / sum)
    const entropy = -probs.reduce((acc, p) => {
      return p > 0 ? acc + p * Math.log2(p) : acc
    }, 0)
    return entropy.toFixed(2)
  })()

  return (
    <div className="layer-inspector">
      <div className="inspector-left">
        <span className="inspector-label">Layer</span>
        <span className="inspector-value">{selectedLayer}</span>
        <span className="inspector-sep">/</span>
        <span className="inspector-dim">{modelInfo.num_layers - 1}</span>
      </div>

      <div className="inspector-mid">
        <div className="inspector-stat">
          <span className="inspector-label">Step</span>
          <span className="inspector-value font-mono">{step}</span>
        </div>
        <div className="inspector-stat">
          <span className="inspector-label">Token</span>
          <span className="inspector-value font-mono">
            &ldquo;{currentSnapshot.token_str}&rdquo;
          </span>
        </div>
        <div className="inspector-stat">
          <span className="inspector-label">Attn time</span>
          <span className="inspector-value font-mono">
            {layer?.attn_time_ms.toFixed(2)}ms
          </span>
        </div>
        <div className="inspector-stat">
          <span className="inspector-label">MLP time</span>
          <span className="inspector-value font-mono">
            {layer?.mlp_time_ms.toFixed(2)}ms
          </span>
        </div>
        {attnEntropy && (
          <div className="inspector-stat">
            <span className="inspector-label">Attn entropy</span>
            <span className="inspector-value font-mono">{attnEntropy} bits</span>
          </div>
        )}
      </div>

      <div className="inspector-right">
        <span className="inspector-label">Top neurons</span>
        <div className="flex gap-1 flex-wrap mt-1">
          {topNeurons.map(({ idx, val }) => (
            <span key={idx} className="neuron-tag">
              #{idx} <span className="neuron-val">{val}</span>
            </span>
          ))}
        </div>
      </div>

      <div className="inspector-progress">
        <div
          className="inspector-progress-bar"
          style={{
            width: `${((step + 1) / Math.max(snapshots.length, 1)) * 100}%`,
          }}
        />
      </div>
    </div>
  )
}
