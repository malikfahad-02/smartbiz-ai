import usePipelineStore, { PIPELINE_STATES } from '@/stores/pipelineStore';
import UploadZone from './UploadZone';
import ProcessingView from './ProcessingView';
import HITLConfirmation from './HITLConfirmation';
import CommittedView from './CommittedView';
import './ReceiptsPage.css';

const steps = [
  { key: PIPELINE_STATES.IDLE, label: 'Upload', number: 1 },
  { key: PIPELINE_STATES.OCR_RUNNING, label: 'OCR Scan', number: 2 },
  { key: PIPELINE_STATES.AGENT_RUNNING, label: 'AI Mapping', number: 3 },
  { key: PIPELINE_STATES.AWAITING_CONFIRMATION, label: 'Review', number: 4 },
  { key: PIPELINE_STATES.COMMITTED, label: 'Complete', number: 5 },
];

const stateOrder = [
  PIPELINE_STATES.IDLE,
  PIPELINE_STATES.OCR_RUNNING,
  PIPELINE_STATES.AGENT_RUNNING,
  PIPELINE_STATES.AWAITING_CONFIRMATION,
  PIPELINE_STATES.COMMITTED,
];

export default function ReceiptsPage() {
  const status = usePipelineStore((s) => s.status);

  const currentIndex = stateOrder.indexOf(status);

  const renderContent = () => {
    switch (status) {
      case PIPELINE_STATES.IDLE:
        return <UploadZone />;
      case PIPELINE_STATES.OCR_RUNNING:
      case PIPELINE_STATES.AGENT_RUNNING:
        return <ProcessingView />;
      case PIPELINE_STATES.AWAITING_CONFIRMATION:
        return <HITLConfirmation />;
      case PIPELINE_STATES.COMMITTED:
        return <CommittedView />;
      default:
        return <UploadZone />;
    }
  };

  return (
    <div className="receipts-page fade-in">
      {/* Pipeline Stepper */}
      <div className="pipeline-stepper">
        {steps.map((step, index) => {
          const isActive = index === currentIndex;
          const isCompleted = index < currentIndex;
          return (
            <div key={step.key} className={`stepper-step ${isActive ? 'active' : ''} ${isCompleted ? 'completed' : ''}`}>
              <div className="stepper-circle">
                {isCompleted ? (
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
                    <polyline points="20 6 9 17 4 12" />
                  </svg>
                ) : (
                  <span>{step.number}</span>
                )}
              </div>
              <span className="stepper-label">{step.label}</span>
              {index < steps.length - 1 && <div className="stepper-connector" />}
            </div>
          );
        })}
      </div>

      {/* Content */}
      <div className="pipeline-content">
        {renderContent()}
      </div>
    </div>
  );
}
