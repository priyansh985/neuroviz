import { create } from 'zustand'
import type { Snapshot, ModelInfo, AvailableModel, HealthInfo } from '../types'

interface NeuroVizStore {
  // ── Model state ──────────────────────────────────────────────────────
  modelInfo: ModelInfo | null
  availableModels: AvailableModel[]
  health: HealthInfo | null
  isLoading: boolean
  isGenerating: boolean

  // ── Generation history ───────────────────────────────────────────────
  snapshots: Snapshot[]           // all steps this run
  currentSnapshot: Snapshot | null
  generatedText: string

  // ── UI selection state ───────────────────────────────────────────────
  selectedLayer: number           // which layer is highlighted
  selectedHead: number            // which attention head
  selectedStep: number            // which generation step (for replay)

  // ── Settings ─────────────────────────────────────────────────────────
  topK: number                    // activation top-K
  temperature: number
  maxNewTokens: number

  // ── Actions ──────────────────────────────────────────────────────────
  setModelInfo: (info: ModelInfo) => void
  setAvailableModels: (models: AvailableModel[]) => void
  setHealth: (h: HealthInfo) => void
  setIsLoading: (v: boolean) => void
  setIsGenerating: (v: boolean) => void

  pushSnapshot: (snap: Snapshot) => void
  resetGeneration: () => void

  setSelectedLayer: (l: number) => void
  setSelectedHead: (h: number) => void
  setSelectedStep: (s: number) => void

  setTopK: (k: number) => void
  setTemperature: (t: number) => void
  setMaxNewTokens: (n: number) => void
}

export const useStore = create<NeuroVizStore>((set, get) => ({
  modelInfo: null,
  availableModels: [],
  health: null,
  isLoading: false,
  isGenerating: false,

  snapshots: [],
  currentSnapshot: null,
  generatedText: '',

  selectedLayer: 0,
  selectedHead: 0,
  selectedStep: -1,    // -1 = live (latest)

  topK: 64,
  temperature: 0.7,
  maxNewTokens: 100,

  setModelInfo: (info) => set({ modelInfo: info, selectedLayer: 0 }),
  setAvailableModels: (models) => set({ availableModels: models }),
  setHealth: (h) => set({ health: h }),
  setIsLoading: (v) => set({ isLoading: v }),
  setIsGenerating: (v) => set({ isGenerating: v }),

  pushSnapshot: (snap) =>
    set((s) => ({
      snapshots: [...s.snapshots, snap],
      currentSnapshot: snap,
      generatedText: s.generatedText + snap.token_str,
    })),

  resetGeneration: () =>
    set({
      snapshots: [],
      currentSnapshot: null,
      generatedText: '',
      selectedStep: -1,
    }),

  setSelectedLayer: (l) => set({ selectedLayer: l }),
  setSelectedHead: (h) => set({ selectedHead: h }),
  setSelectedStep: (s) => {
    const { snapshots } = get()
    const snap = s === -1 ? snapshots[snapshots.length - 1] : snapshots[s]
    set({ selectedStep: s, currentSnapshot: snap ?? null })
  },

  setTopK: (k) => set({ topK: k }),
  setTemperature: (t) => set({ temperature: t }),
  setMaxNewTokens: (n) => set({ maxNewTokens: n }),
}))
