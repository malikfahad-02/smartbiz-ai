import { motion } from 'framer-motion';
import { HiOutlineCheckCircle, HiOutlineXCircle, HiOutlineArrowPath } from 'react-icons/hi2';
import usePipelineStore from '@/stores/pipelineStore';
import Button from '@/components/UI/Button';
import './CommittedView.css';

export default function CommittedView() {
  const { commitResult, wasDiscarded, reset } = usePipelineStore();

  return (
    <div className="committed-view fade-in">
      <div className="committed-card card-static">
        {/* Icon */}
        <motion.div
          className={`committed-icon-wrap ${wasDiscarded ? 'discarded' : 'success'}`}
          initial={{ scale: 0 }}
          animate={{ scale: 1 }}
          transition={{ type: 'spring', stiffness: 200, damping: 15 }}
        >
          {wasDiscarded ? (
            <HiOutlineXCircle />
          ) : (
            <HiOutlineCheckCircle />
          )}
        </motion.div>

        {/* Confetti particles (success only) */}
        {!wasDiscarded && (
          <div className="confetti-container">
            {Array.from({ length: 20 }, (_, i) => (
              <motion.div
                key={i}
                className="confetti-particle"
                initial={{
                  opacity: 1,
                  x: 0,
                  y: 0,
                  scale: 1,
                }}
                animate={{
                  opacity: 0,
                  x: (Math.random() - 0.5) * 300,
                  y: (Math.random() - 0.5) * 300,
                  scale: 0,
                  rotate: Math.random() * 360,
                }}
                transition={{ duration: 1.5, delay: 0.2 + Math.random() * 0.3 }}
                style={{
                  background: ['#3b82f6', '#8b5cf6', '#10b981', '#f59e0b', '#ef4444'][i % 5],
                  width: Math.random() * 8 + 4,
                  height: Math.random() * 8 + 4,
                  borderRadius: Math.random() > 0.5 ? '50%' : '2px',
                }}
              />
            ))}
          </div>
        )}

        {/* Message */}
        <motion.div
          className="committed-info"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
        >
          <h2 className={wasDiscarded ? '' : 'gradient-text'}>
            {wasDiscarded ? 'Changes Discarded' : 'Successfully Committed!'}
          </h2>
          <p>{commitResult?.message || (wasDiscarded ? 'No data was written to the database.' : 'All actions executed successfully.')}</p>
        </motion.div>

        {/* Details */}
        {!wasDiscarded && commitResult?.details && (
          <motion.div
            className="committed-details"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 0.5 }}
          >
            {commitResult.details.map((detail, i) => (
              <div key={i} className="committed-detail-item">
                <span className="committed-detail-check">✓</span>
                <span>{detail}</span>
              </div>
            ))}
          </motion.div>
        )}

        {/* Reset */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.6 }}
        >
          <Button variant="primary" size="lg" icon={HiOutlineArrowPath} onClick={reset}>
            Process Another Receipt
          </Button>
        </motion.div>
      </div>
    </div>
  );
}
