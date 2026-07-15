/**
 * OnboardingModal.jsx
 * A 4-slide first-login walkthrough. Direction-aware slide animations (Next →
 * from the right, Back → from the left), animated progress dots, Skip/Back/Next,
 * and a final "Get Started" CTA. Accessible: aria-modal, focus trap, Esc closes.
 *
 * "First login" detection + persistence is handled by the caller (DashboardPage)
 * via the localStorage key smartbiz_onboarding_done_{user_id}. onClose() is
 * called on Skip, on completing the final slide, and on Esc.
 */

import { useEffect, useRef, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ChevronLeft, ChevronRight, X } from 'lucide-react';

const SLIDES = [
  {
    icon: '🤖',
    title: 'Welcome to SmartBiz AI',
    subtitle: 'Your intelligent business assistant',
    body:
      'SmartBiz AI manages your entire business — inventory, sales, HR, finance, '
      + 'production, and supply chain — all in one place. Your AI assistant can '
      + 'answer business questions in plain language, day or night.',
  },
  {
    icon: '💬',
    title: 'Just ask, in your own words',
    subtitle: 'The AI understands natural language',
    body: "You don't need to learn commands or menus. Just type what you want to know:",
    examples: [
      "What were today's total sales?",
      'Show me items low in stock',
      'Who is absent today?',
      'P&L for this month',
    ],
    tip: 'Tip: The chat button is always available at the bottom of every page.',
  },
  {
    icon: '📦',
    title: 'Your modules, at a glance',
    subtitle: 'Everything is connected',
    modules: [
      { icon: '📦', name: 'Inventory', desc: 'Track stock levels' },
      { icon: '💰', name: 'Sales', desc: 'Record transactions' },
      { icon: '💵', name: 'Finance', desc: 'P&L and expenses' },
      { icon: '👥', name: 'HR', desc: 'Staff and attendance' },
      { icon: '🏭', name: 'Production', desc: 'Manufacturing batches' },
      { icon: '🚚', name: 'Supply Chain', desc: 'Vendors and orders' },
    ],
    tip: 'Each module is linked — a sale automatically updates inventory and finance.',
  },
  {
    icon: '🚀',
    title: "You're ready to go",
    subtitle: 'Start with something simple',
    body: 'Here are the first things most business owners do:',
    steps: [
      { step: '1', text: 'Add your products to Inventory' },
      { step: '2', text: 'Process your first sale via the AI chat' },
      { step: '3', text: 'Upload a supplier receipt to auto-record expenses' },
      { step: '4', text: 'Check your dashboard for live business insights' },
    ],
    cta: 'Get Started',
  },
];

export default function OnboardingModal({ onClose }) {
  const [index, setIndex] = useState(0);
  const [direction, setDirection] = useState(1); // 1 = forward, -1 = back
  const modalRef = useRef(null);

  const isLast = index === SLIDES.length - 1;
  const slide = SLIDES[index];

  const next = () => {
    if (isLast) { onClose(); return; }
    setDirection(1);
    setIndex((i) => Math.min(i + 1, SLIDES.length - 1));
  };
  const back = () => {
    setDirection(-1);
    setIndex((i) => Math.max(i - 1, 0));
  };

  // Esc closes; focus trap keeps Tab inside the modal.
  useEffect(() => {
    document.body.style.overflow = 'hidden';
    const node = modalRef.current;
    node?.focus();

    const onKey = (e) => {
      if (e.key === 'Escape') { onClose(); return; }
      if (e.key !== 'Tab' || !node) return;
      const focusable = node.querySelectorAll(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
      );
      if (focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    };
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.body.style.overflow = '';
    };
  }, [onClose]);

  return (
    <AnimatePresence>
      <div style={S.overlay} onClick={onClose}>
        <motion.div
          ref={modalRef}
          tabIndex={-1}
          role="dialog"
          aria-modal="true"
          aria-label="Product introduction"
          onClick={(e) => e.stopPropagation()}
          style={S.modal}
          initial={{ opacity: 0, scale: 0.95, y: 20 }}
          animate={{ opacity: 1, scale: 1, y: 0 }}
          exit={{ opacity: 0, scale: 0.95, y: 20 }}
          transition={{ duration: 0.2 }}
        >
          {/* Top: icon + progress dots */}
          <div style={S.top}>
            <div style={{ fontSize: 48, lineHeight: 1 }}>{slide.icon}</div>
            <div style={S.dots} aria-hidden="true">
              {SLIDES.map((_, i) => (
                <motion.span
                  key={i}
                  animate={{ width: i === index ? 24 : 8, backgroundColor: i === index ? '#534AB7' : 'rgba(255,255,255,0.2)' }}
                  transition={{ duration: 0.2 }}
                  style={S.dot}
                />
              ))}
            </div>
          </div>

          {/* Animated slide content */}
          <div style={S.contentWrap}>
            <AnimatePresence mode="wait" custom={direction}>
              <motion.div
                key={index}
                custom={direction}
                initial={{ opacity: 0, x: direction * 30 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: direction * -30 }}
                transition={{ duration: 0.2 }}
              >
                <h2 style={S.title}>{slide.title}</h2>
                <p style={S.subtitle}>{slide.subtitle}</p>

                {slide.body && <p style={S.body}>{slide.body}</p>}

                {slide.examples && (
                  <div style={S.examples}>
                    {slide.examples.map((ex) => (
                      <div key={ex} style={S.exampleChip}>“{ex}”</div>
                    ))}
                  </div>
                )}

                {slide.modules && (
                  <div style={S.moduleGrid}>
                    {slide.modules.map((m) => (
                      <div key={m.name} style={S.moduleCard}>
                        <span style={{ fontSize: 22 }}>{m.icon}</span>
                        <div>
                          <div style={S.moduleName}>{m.name}</div>
                          <div style={S.moduleDesc}>{m.desc}</div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {slide.steps && (
                  <div style={S.steps}>
                    {slide.steps.map((s) => (
                      <div key={s.step} style={S.stepRow}>
                        <span style={S.stepNum}>{s.step}</span>
                        <span style={S.stepText}>{s.text}</span>
                      </div>
                    ))}
                  </div>
                )}

                {slide.tip && <div style={S.tip}>💡 {slide.tip}</div>}
              </motion.div>
            </AnimatePresence>
          </div>

          {/* Bottom: Skip on left, Back/Next on right */}
          <div style={S.footer}>
            <button type="button" onClick={onClose} style={S.skip}>Skip introduction</button>
            <div style={{ display: 'flex', gap: 10 }}>
              {index > 0 && (
                <button type="button" onClick={back} style={S.backBtn}>
                  <ChevronLeft size={16} /> Back
                </button>
              )}
              <button type="button" onClick={next} style={isLast ? S.ctaBtn : S.nextBtn}>
                {isLast ? (slide.cta || 'Get Started') : <>Next <ChevronRight size={16} /></>}
              </button>
            </div>
          </div>

          {/* Corner close */}
          <button type="button" onClick={onClose} style={S.close} aria-label="Close introduction">
            <X size={18} />
          </button>
        </motion.div>
      </div>
    </AnimatePresence>
  );
}

const S = {
  overlay: {
    position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.7)',
    display: 'flex', alignItems: 'center', justifyContent: 'center',
    zIndex: 2000, padding: 16,
  },
  modal: {
    position: 'relative', width: '100%', maxWidth: 520,
    background: '#22223a', border: '1px solid rgba(255,255,255,0.1)',
    borderRadius: 16, padding: 32, color: '#e0dff5',
    boxShadow: '0 20px 60px rgba(0,0,0,0.5)',
  },
  top: { display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 14, marginBottom: 18 },
  dots: { display: 'flex', alignItems: 'center', gap: 6 },
  dot: { height: 8, borderRadius: 8, display: 'inline-block' },
  contentWrap: { minHeight: 230 },
  title: { margin: 0, fontSize: 24, fontWeight: 700, color: '#e0dff5', textAlign: 'center' },
  subtitle: { margin: '6px 0 16px', fontSize: 14, color: '#888780', textAlign: 'center' },
  body: { margin: '0 0 14px', fontSize: 14, lineHeight: 1.6, color: '#c9c7e0', textAlign: 'center' },
  examples: { display: 'flex', flexDirection: 'column', gap: 8, margin: '4px 0 6px' },
  exampleChip: {
    background: '#16162a', border: '0.5px solid rgba(255,255,255,0.07)',
    borderRadius: 8, padding: '9px 14px', fontSize: 13, color: '#afa9ec', fontStyle: 'italic',
  },
  moduleGrid: { display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 10, margin: '4px 0 6px' },
  moduleCard: {
    display: 'flex', alignItems: 'center', gap: 10,
    background: '#16162a', border: '0.5px solid rgba(255,255,255,0.07)',
    borderRadius: 10, padding: '10px 12px',
  },
  moduleName: { fontSize: 13, fontWeight: 700, color: '#e0dff5' },
  moduleDesc: { fontSize: 11, color: '#888780' },
  steps: { display: 'flex', flexDirection: 'column', gap: 10, margin: '4px 0 6px' },
  stepRow: { display: 'flex', alignItems: 'center', gap: 12 },
  stepNum: {
    flexShrink: 0, width: 24, height: 24, borderRadius: '50%',
    background: '#534AB7', color: '#fff', fontSize: 12, fontWeight: 700,
    display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
  },
  stepText: { fontSize: 13.5, color: '#c9c7e0' },
  tip: {
    marginTop: 14, padding: '10px 14px', fontSize: 12.5, lineHeight: 1.5,
    background: 'rgba(83,74,183,0.1)', border: '1px solid rgba(175,169,236,0.2)',
    borderRadius: 8, color: '#afa9ec',
  },
  footer: { display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginTop: 24 },
  skip: { background: 'none', border: 'none', color: '#888780', fontSize: 13, cursor: 'pointer', padding: 4 },
  backBtn: {
    display: 'inline-flex', alignItems: 'center', gap: 4,
    background: 'transparent', border: '1px solid rgba(255,255,255,0.18)',
    color: '#e0dff5', borderRadius: 8, padding: '8px 14px', fontSize: 13, fontWeight: 600, cursor: 'pointer',
  },
  nextBtn: {
    display: 'inline-flex', alignItems: 'center', gap: 4,
    background: '#534AB7', border: 'none', color: '#fff',
    borderRadius: 8, padding: '8px 18px', fontSize: 13, fontWeight: 700, cursor: 'pointer',
  },
  ctaBtn: {
    display: 'inline-flex', alignItems: 'center', gap: 4,
    background: '#1D9E75', border: 'none', color: '#fff',
    borderRadius: 8, padding: '8px 20px', fontSize: 13, fontWeight: 700, cursor: 'pointer',
  },
  close: {
    position: 'absolute', top: 14, right: 14, background: 'none', border: 'none',
    color: '#888780', cursor: 'pointer', padding: 4, lineHeight: 0,
  },
};
