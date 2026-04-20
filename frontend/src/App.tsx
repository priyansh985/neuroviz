import Sidebar from './components/layout/Sidebar'
import LayerInspector from './components/layout/LayerInspector'
import ReplayScrubber from './components/layout/ReplayScrubber'
import StatsBar from './components/layout/StatsBar'
import ActivationHeatmap from './components/panels/ActivationHeatmap'
import AttentionArc from './components/panels/AttentionArc'
import LogitLens from './components/panels/LogitLens'
import TokenConfidence from './components/panels/TokenConfidence'
import TimingProfiler from './components/panels/TimingProfiler'
import NeuronClusters from './components/panels/NeuronClusters'
import ActivationSteering from './components/panels/ActivationSteering'
import { useStore } from './store'

export default function App() {
  const { isGenerating, snapshots } = useStore()
  const hasData = snapshots.length > 0

  return (
    <div className="app-shell">
      <Sidebar />
      <main className="main-content">
        {hasData && <StatsBar />}
        {hasData && <ReplayScrubber />}
        <LayerInspector />
        {isGenerating && (
          <div className="gen-status-bar">
            <span className="spinner" />
            <span>Generating — {snapshots.length} token{snapshots.length !== 1 ? 's' : ''} so far</span>
          </div>
        )}
        {hasData || isGenerating ? (
          <div className="panel-grid">
            <div className="col-span-2"><ActivationHeatmap /></div>
            <AttentionArc />
            <LogitLens />
            <TimingProfiler />
            <TokenConfidence />
            <NeuronClusters />
            <ActivationSteering />
          </div>
        ) : (
          <div className="welcome-state">
            <div className="welcome-icon">⬡</div>
            <h2>Load a model and run a prompt</h2>
            <p>Eight live panels update token-by-token — activations, attention, predictions, timing and more.</p>
            <div className="welcome-steps">
              <div className="welcome-step"><span className="step-num">1</span><span>Select a model from the sidebar</span></div>
              <div className="welcome-step"><span className="step-num">2</span><span>Click <strong>Load model</strong></span></div>
              <div className="welcome-step"><span className="step-num">3</span><span>Enter a prompt and press <strong>Run</strong></span></div>
            </div>
          </div>
        )}
      </main>
    </div>
  )
}
