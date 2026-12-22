import { create } from 'zustand'
import type { PredictionResponse } from '../api/client'

interface AnalysisState {
  result: PredictionResponse | null
  fileNames: string[]
  analyzedAt: string | null
  sceneSnapshot: string | null
  setAnalysis: (result: PredictionResponse, fileNames: string[]) => void
  setSceneSnapshot: (snapshot: string) => void
  clearAnalysis: () => void
}

export const useAnalysisStore = create<AnalysisState>((set) => ({
  result: null,
  fileNames: [],
  analyzedAt: null,
  sceneSnapshot: null,
  setAnalysis: (result, fileNames) =>
    set({
      result,
      fileNames,
      analyzedAt: new Date().toISOString(),
      sceneSnapshot: null,
    }),
  setSceneSnapshot: (sceneSnapshot) => set({ sceneSnapshot }),
  clearAnalysis: () =>
    set({ result: null, fileNames: [], analyzedAt: null, sceneSnapshot: null }),
}))
