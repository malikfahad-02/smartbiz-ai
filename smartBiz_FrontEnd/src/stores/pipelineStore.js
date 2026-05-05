import { create } from 'zustand';
import { uploadReceipt, confirmAction } from '@/services/api';

export const PIPELINE_STATES = {
  IDLE: 'IDLE',
  OCR_RUNNING: 'OCR_RUNNING',
  AGENT_RUNNING: 'AGENT_RUNNING',
  AWAITING_CONFIRMATION: 'AWAITING_CONFIRMATION',
  COMMITTED: 'COMMITTED',
};

const usePipelineStore = create((set, get) => ({
  status: PIPELINE_STATES.IDLE,
  image: null,
  imagePreview: null,
  command: '',
  ocrResult: null,
  agentPayload: null,
  commitResult: null,
  error: null,
  wasDiscarded: false,

  setCommand: (command) => set({ command }),

  setImage: (file) => {
    const preview = file ? URL.createObjectURL(file) : null;
    set({ image: file, imagePreview: preview });
  },

  startPipeline: async () => {
    const { image, command } = get();
    if (!image) {
      set({ error: 'Please upload a receipt image' });
      return;
    }

    // Visual: show OCR phase
    set({ status: PIPELINE_STATES.OCR_RUNNING, error: null });

    try {
      // Single API call does OCR + Agent together
      const result = await uploadReceipt(image, command);

      if (!result.success) {
        throw new Error(result.error || 'Pipeline failed');
      }

      const { ocr_result, pending_action, agent_error } = result.data;

      // Store OCR result, show Agent phase briefly
      set({ ocrResult: ocr_result, status: PIPELINE_STATES.AGENT_RUNNING });

      // Brief pause so the user sees the Agent step in the stepper
      await new Promise((r) => setTimeout(r, 600));

      if (!pending_action) {
        throw new Error(agent_error || 'AI agent could not parse the receipt');
      }

      set({
        agentPayload: pending_action,
        status: PIPELINE_STATES.AWAITING_CONFIRMATION,
      });
    } catch (err) {
      set({
        status: PIPELINE_STATES.IDLE,
        error: err.message || 'Pipeline failed',
      });
    }
  },

  updatePayload: (updatedPayload) => {
    set({ agentPayload: updatedPayload });
  },

  confirm: async () => {
    const { agentPayload } = get();
    set({ status: PIPELINE_STATES.COMMITTED, wasDiscarded: false });
    try {
      const result = await confirmAction(agentPayload);
      if (!result.success) {
        throw new Error(result.error || 'Commit failed');
      }
      set({ commitResult: result.data });
    } catch (err) {
      set({ error: err.message || 'Commit failed' });
    }
  },

  discard: () => {
    set({
      status: PIPELINE_STATES.COMMITTED,
      wasDiscarded: true,
      commitResult: { message: 'No data was written to database', ok: true },
    });
  },

  reset: () => {
    const { imagePreview } = get();
    if (imagePreview) URL.revokeObjectURL(imagePreview);
    set({
      status: PIPELINE_STATES.IDLE,
      image: null,
      imagePreview: null,
      command: '',
      ocrResult: null,
      agentPayload: null,
      commitResult: null,
      error: null,
      wasDiscarded: false,
    });
  },
}));

export default usePipelineStore;