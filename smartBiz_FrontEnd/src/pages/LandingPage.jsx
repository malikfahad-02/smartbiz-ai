import { useState, useEffect, useRef, Fragment } from 'react';
import { useNavigate } from 'react-router-dom';
import './LandingPage.css';

/* ============================================================================
   Hardcoded content
   ============================================================================ */
const DEMO_EXCHANGES = [
  {
    user: "What were today's total sales?",
    bot:  "Today's sales totalled Rs. 149,985 across 3 transactions. Samsung Phone was the top seller.",
  },
  {
    user: "Show me items low in stock",
    bot:  "3 items are below reorder level: Tuc Biscuit (2 left), Milk 1L (5 left), USB Cable (1 left).",
  },
  {
    user: "Who is absent today?",
    bot:  "No absences today — all 6 employees are marked Present.",
  },
  {
    user: "Sell 2 Samsung Phone to Ahmed",
    bot:  "✓ Sale confirmed: 2× Samsung Phone @ Rs. 24,997 each. Total: Rs. 49,994. Invoice generated.",
  },
  {
    user: "P&L for this month",
    bot:  "June 2026 — Revenue: Rs. 312,500 · Expenses: Rs. 98,200 · Net Profit: Rs. 214,300 (68.6% margin).",
  },
  {
    user: "Assign Ahmed to build 50 Samsung Mobiles by 2026-07-15",
    bot:  "✓ Production batch created: 50× Samsung Mobile, assigned to Ahmed Hassan, deadline Jul 15.",
  },
];

const STATS = [
  { num: 15, suffix: '+', label: 'Active ERP Modules', color: 'var(--purple-soft)' },
  { text: 'Qwen',         label: '2.5-7B Intelligence', color: 'var(--green)' },
  { num: 100, suffix: '%', label: 'HITL Confirmed Writes', color: 'var(--purple-soft)' },
  { num: 0,               label: 'Direct SQL from LLM', color: 'var(--green)' },
];

const MODULES = [
  { icon: "📦", name: "Inventory", color: "#AFA9EC", tag: "FIFO Enabled",
    description: "Real-time stock tracking with FIFO batch deduction, expiry dates, and automatic low-stock alerts." },
  { icon: "🧱", name: "Raw Materials", color: "#5DCAA5", tag: "Separate Table",
    description: "Separate raw materials inventory for manufacturing inputs, with supplier and lead-time tracking." },
  { icon: "💰", name: "Sales", color: "#EF9F27", tag: "AI-Driven",
    description: "Process sales via natural language chat. Inventory deducts, invoice PDFs generate, finance records — all at once." },
  { icon: "💵", name: "Finance", color: "#5DCAA5", tag: "Auto-Recorded",
    description: "Automatic REVENUE and EXPENSE entries with P&L reports, expense breakdowns, and PDF exports." },
  { icon: "👥", name: "HR & Employees", color: "#AFA9EC", tag: "Role-Scoped",
    description: "Employee profiles, department management, salary tracking, and role-based data access per team member." },
  { icon: "📋", name: "Attendance", color: "#EF9F27", tag: "Payroll-Linked",
    description: "Mark daily attendance in one click. Leave requests, approval flow, and payroll-ready monthly summaries." },
  { icon: "🏭", name: "Production", color: "#534AB7", tag: "BOM Automation",
    description: "Create production batches with a Bill of Materials. Marking a batch FINISHED auto-deducts raw materials and adds finished goods." },
  { icon: "🚚", name: "Supply Chain", color: "#5DCAA5", tag: "Auto-Reorder",
    description: "Vendor management, purchase order lifecycle, stockout forecasting, and automatic daily reorder jobs." },
  { icon: "🧾", name: "Receipt OCR", color: "#EF9F27", tag: "LayoutLMv3",
    description: "Photograph a supplier receipt. EasyOCR + LayoutLMv3 extracts line items. One tap confirms inventory and expense recording." },
  { icon: "👤", name: "Customers", color: "#AFA9EC", tag: "Auto-Created",
    description: "Customer profiles auto-created during each sale. Full contact history and purchase records always available." },
  { icon: "📊", name: "Executive Dashboard", color: "#534AB7", tag: "AI Summary",
    description: "Cross-module KPIs: labor efficiency, COGS, gross margin, PO fulfillment, payroll ratio — plus a daily AI-written 3-sentence summary." },
  { icon: "🔐", name: "Audit Log", color: "#5DCAA5", tag: "Append-Only",
    description: "Every financial write is logged with before/after snapshots. Immutable, append-only, with a human-readable diff viewer." },
  { icon: "🗣️", name: "AI Chat Agent", color: "#AFA9EC", tag: "HITL Confirmed",
    description: "Powered by Qwen 2.5-7B. Understands natural language, routes to the right module, and always confirms before writing anything." },
  { icon: "🔒", name: "Role-Based Access", color: "#EF9F27", tag: "4-Role RBAC",
    description: "Admin, Manager, Cashier, Accountant — each role sees only what they need. Enforced at the database level, not just the UI." },
  { icon: "👍", name: "AI Feedback Loop", color: "#534AB7", tag: "Self-Improving",
    description: "Users flag bad AI responses with a thumbs-down. Admins see flagged-query analytics to continuously improve routing." },
];

const STEPS = [
  { icon: "🗨️", title: "You type",
    desc: "Type your question or instruction in plain language. No commands, no menus, no training required." },
  { icon: "🧠", title: "AI understands",
    desc: "Qwen 2.5-7B classifies your intent, checks live data, and prepares a response grounded in your real business data." },
  { icon: "✅", title: "You confirm, it acts",
    desc: "You see a preview of the action before it happens. One tap confirms. Inventory updates, finance records, audit log — all in the same instant." },
];

const TECH = [
  "Qwen 2.5-7B", "React 19", "FastAPI", "PostgreSQL", "LayoutLMv3",
  "EasyOCR", "pgvector", "SQLModel", "APScheduler", "sentence-transformers",
  "fpdf2", "JWT + RBAC", "Python 3.12", "Vite",
];

const TEAM = [
  { name: "Fahad Hassan", initials: "FH", roll: "FA22-BCS-078", role: "AI / ML Engineer",
    linkedin: "https://www.linkedin.com/in/malik-fahad-hassan/", accentColor: "#534AB7" },
  { name: "Awais Khan", initials: "AK", roll: "FA22-BCS-048", role: "Frontend Developer",
    linkedin: "https://www.linkedin.com/in/awais-khan-152077240/", accentColor: "#5DCAA5" },
  { name: "Yazdan Ali", initials: "YA", roll: "FA22-BCS-042", role: "Database Engineer",
    linkedin: "https://www.linkedin.com/in/yazdanali1/", accentColor: "#EF9F27" },
];

/* ============================================================================
   Hooks & small components
   ============================================================================ */
function useInView(threshold = 0.15) {
  const ref = useRef(null);
  const [inView, setInView] = useState(false);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const observer = new IntersectionObserver(
      ([entry]) => { if (entry.isIntersecting) setInView(true); },
      { threshold }
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [threshold]);
  return [ref, inView];
}

function HexLogo({ size = 26, gradId = 'lpHex' }) {
  return (
    <svg className="lp-hex" width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true"
      style={{ width: size, height: size }}>
      <defs>
        <linearGradient id={gradId} x1="0" y1="0" x2="24" y2="24" gradientUnits="userSpaceOnUse">
          <stop stopColor="#534AB7" />
          <stop offset="1" stopColor="#AFA9EC" />
        </linearGradient>
      </defs>
      <path d="M12 1.5l9.09 5.25v10.5L12 22.5l-9.09-5.25V6.75L12 1.5z" fill={`url(#${gradId})`} />
    </svg>
  );
}

function LinkedInIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
      <path d="M20.45 20.45h-3.56v-5.57c0-1.33-.02-3.04-1.85-3.04-1.85 0-2.14 1.45-2.14 2.94v5.67H9.35V9h3.42v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.07 2.07 0 110-4.14 2.07 2.07 0 010 4.14zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.8 0 0 .78 0 1.75v20.5C0 23.22.8 24 1.77 24h20.45c.98 0 1.78-.78 1.78-1.75V1.75C24 .78 23.2 0 22.22 0z" />
    </svg>
  );
}

function CountUp({ target, prefix = '', suffix = '', start, duration = 1200 }) {
  const [val, setVal] = useState(0);
  useEffect(() => {
    if (!start) return;
    if (target === 0) { setVal(0); return; }
    let raf;
    const t0 = performance.now();
    const tick = (now) => {
      const p = Math.min((now - t0) / duration, 1);
      // easeOutCubic
      const eased = 1 - Math.pow(1 - p, 3);
      setVal(Math.round(eased * target));
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [start, target, duration]);
  return <>{prefix}{val}{suffix}</>;
}

/* ── Section header helper ──────────────────────────────────────────────── */
function SectionHead({ eyebrow, title, sub }) {
  const [ref, inView] = useInView();
  return (
    <div ref={ref} className={`lp-section-head ${inView ? 'anim-visible' : 'anim-hidden'}`}>
      <div className="lp-eyebrow">{eyebrow}</div>
      <h2 className="lp-h2">{title}</h2>
      {sub && <p className="lp-sub">{sub}</p>}
    </div>
  );
}

/* ============================================================================
   Live AI demo widget
   ============================================================================ */
function DemoWidget() {
  const [index, setIndex] = useState(0);
  const [userText, setUserText] = useState('');
  const [botText, setBotText] = useState('');
  const [phase, setPhase] = useState('typingUser'); // typingUser | thinking | typingBot | hold

  useEffect(() => {
    const ex = DEMO_EXCHANGES[index];
    setUserText('');
    setBotText('');
    setPhase('typingUser');
    const timers = [];

    let ui = 0;
    const typeUser = setInterval(() => {
      ui += 1;
      setUserText(ex.user.slice(0, ui));
      if (ui >= ex.user.length) {
        clearInterval(typeUser);
        setPhase('thinking');
        const think = setTimeout(() => {
          setPhase('typingBot');
          let bi = 0;
          const typeBot = setInterval(() => {
            bi += 1;
            setBotText(ex.bot.slice(0, bi));
            if (bi >= ex.bot.length) {
              clearInterval(typeBot);
              setPhase('hold');
              const hold = setTimeout(() => {
                setIndex((p) => (p + 1) % DEMO_EXCHANGES.length);
              }, 2000);
              timers.push(hold);
            }
          }, 15);
          timers.push(typeBot);
        }, 800);
        timers.push(think);
      }
    }, 35);
    timers.push(typeUser);

    return () => timers.forEach((t) => { clearTimeout(t); clearInterval(t); });
  }, [index]);

  const showBotRow = phase === 'thinking' || phase === 'typingBot' || phase === 'hold';

  return (
    <div className="lp-demo-wrap">
      <div className="lp-demo">
        <div className="lp-demo-header">
          <div className="lp-demo-dots">
            <span className="lp-demo-dot r" />
            <span className="lp-demo-dot y" />
            <span className="lp-demo-dot g" />
          </div>
          <span className="lp-demo-title">SmartBiz AI</span>
        </div>
        <div className="lp-demo-body">
          <div className="lp-msg-row user">
            <div className="lp-bubble user">
              {userText}
              {phase === 'typingUser' && <span className="lp-caret" />}
            </div>
          </div>

          {showBotRow && (
            <div className="lp-msg-row bot">
              <div className="lp-avatar">AI</div>
              <div className="lp-bubble bot">
                {phase === 'thinking' ? (
                  <span className="lp-thinking"><span /><span /><span /></span>
                ) : (
                  <>
                    {botText}
                    {phase === 'typingBot' && <span className="lp-caret" />}
                  </>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
      <p className="lp-demo-caption">Live demo — real queries answered by Qwen 2.5-7B</p>
    </div>
  );
}

/* ============================================================================
   Main page
   ============================================================================ */
export default function LandingPage() {
  const navigate = useNavigate();
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 60);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  const scrollToModules = () => {
    document.getElementById('modules')?.scrollIntoView({ behavior: 'smooth' });
  };

  const [modulesRef, modulesInView] = useInView(0.05);
  const [stepsRef, stepsInView] = useInView(0.15);
  const [techRef, techInView] = useInView(0.2);
  const [teamRef, teamInView] = useInView(0.1);
  const [statsRef, statsInView] = useInView(0.4);

  return (
    <div className="landing-root">
      {/* ─────────────── NAVBAR ─────────────── */}
      <nav className={`lp-nav ${scrolled ? 'scrolled' : ''}`}>
        <div className="lp-brand">
          <HexLogo gradId="lpHexNav" />
          <span className="lp-brand-name">SmartBiz AI</span>
        </div>
        <div className="lp-nav-actions">
          <button className="lp-btn lp-btn-ghost" onClick={() => navigate('/login')}>Log In</button>
          <button className="lp-btn lp-btn-filled" onClick={() => navigate('/signup')}>Sign Up</button>
        </div>
      </nav>

      {/* ─────────────── HERO ─────────────── */}
      <header className="lp-hero">
        <div className="lp-hero-orb" />
        <div className="lp-hero-grid" />
        <div className="lp-hero-content">
          <span className="lp-badge">✦ AI-Powered ERP for Pakistani SMEs</span>
          <h1 className="lp-hero-title">
            Manage your business<br />by just <span className="lp-grad-text">talking</span> to it.
          </h1>
          <p className="lp-hero-sub">
            SmartBiz AI replaces your spreadsheets, registers, and guesswork with an intelligent
            assistant that understands plain language — and keeps every rupee, every batch, every
            employee, fully in order.
          </p>

          <DemoWidget />

          <div className="lp-hero-ctas">
            <button className="lp-btn lp-btn-filled lp-btn-lg" onClick={() => navigate('/signup')}>
              Start Free →
            </button>
            <button className="lp-btn lp-btn-ghost lp-btn-lg" onClick={scrollToModules}>
              See how it works ↓
            </button>
          </div>
        </div>
      </header>

      {/* ─────────────── STATS STRIP ─────────────── */}
      <section className="lp-stats" ref={statsRef}>
        {STATS.map((s, i) => (
          <div className="lp-stat" key={i}>
            <div className="lp-stat-num" style={{ color: s.color }}>
              {typeof s.num === 'number'
                ? <CountUp target={s.num} suffix={s.suffix || ''} start={statsInView} />
                : s.text}
            </div>
            <div className="lp-stat-label">{s.label}</div>
          </div>
        ))}
      </section>

      {/* ─────────────── MODULES ─────────────── */}
      <section className="lp-section" id="modules">
        <SectionHead
          eyebrow="WHAT IT DOES"
          title="Everything your business needs, in one place."
          sub="From first sale to monthly payroll — SmartBiz AI handles it all, and your team never needs to touch a spreadsheet again."
        />
        <div className="lp-modules-grid" ref={modulesRef}>
          {MODULES.map((m, i) => (
            <div
              key={m.name}
              className={`lp-module-card ${modulesInView ? 'anim-visible' : 'anim-hidden'}`}
              style={{ transitionDelay: `${i * 0.08}s` }}
            >
              <div className="lp-module-top">
                <span className="lp-module-icon" style={{ filter: `drop-shadow(0 0 10px ${m.color}44)` }}>{m.icon}</span>
                <span className="lp-tag">{m.tag}</span>
              </div>
              <div className="lp-module-name" style={{ color: m.color }}>{m.name}</div>
              <p className="lp-module-desc">{m.description}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ─────────────── HOW IT WORKS ─────────────── */}
      <section className="lp-section">
        <SectionHead eyebrow="HOW IT WORKS" title="From question to action in seconds." />
        <div className="lp-steps" ref={stepsRef}>
          {STEPS.map((step, i) => (
            <Fragment key={step.title}>
              <div
                className={`lp-step ${stepsInView ? 'anim-visible' : 'anim-hidden'}`}
                style={{ transitionDelay: `${i * 0.15}s` }}
              >
                <span className="lp-step-num">{`0${i + 1}`}</span>
                <div className="lp-step-inner">
                  <div className="lp-step-icon">{step.icon}</div>
                  <div className="lp-step-title">{step.title}</div>
                  <p className="lp-step-desc">{step.desc}</p>
                </div>
              </div>
              {i < STEPS.length - 1 && <div className="lp-step-connector" aria-hidden="true" />}
            </Fragment>
          ))}
        </div>
      </section>

      {/* ─────────────── TECH STACK ─────────────── */}
      <section className="lp-section lp-tech" ref={techRef}>
        <div className="lp-eyebrow">BUILT WITH</div>
        <div className="lp-tech-track">
          {TECH.map((t, i) => (
            <span
              key={t}
              className={`lp-tech-badge ${techInView ? 'anim-visible' : 'anim-hidden'}`}
              style={{ transitionDelay: `${i * 0.04}s` }}
            >
              {t}
            </span>
          ))}
        </div>
      </section>

      {/* ─────────────── TEAM ─────────────── */}
      <section className="lp-section" id="team">
        <SectionHead
          eyebrow="THE TEAM"
          title="Built by three engineers at COMSATS University Islamabad."
          sub="Final Year Project — Bachelor of Science in Computer Science (2022–2026) · Abbottabad Campus, Department of Computer Science"
        />
        <div className="lp-team-grid" ref={teamRef}>
          {TEAM.map((member, i) => (
            <div
              key={member.name}
              className={`lp-team-card ${teamInView ? 'anim-visible' : 'anim-hidden'}`}
              style={{ transitionDelay: `${i * 0.15}s` }}
            >
              <div
                className="lp-team-avatar"
                style={{ background: `linear-gradient(135deg, ${member.accentColor} 0%, #AFA9EC 100%)` }}
              >
                {member.initials}
              </div>
              <div className="lp-team-name">{member.name}</div>
              <div className="lp-team-roll">{member.roll}</div>
              <div
                className="lp-team-role"
                style={{ color: member.accentColor, background: `${member.accentColor}1f`, borderColor: `${member.accentColor}40` }}
              >
                {member.role}
              </div>
              <a className="lp-team-linkedin" href={member.linkedin} target="_blank" rel="noopener noreferrer">
                <LinkedInIcon /> LinkedIn Profile
              </a>
            </div>
          ))}
        </div>

        <div className="lp-supervisor">
          <div className="lp-supervisor-divider" />
          <div className="lp-supervisor-label">PROJECT SUPERVISOR</div>
          <div className="lp-supervisor-name">Miss Gul-e-Laraib</div>
          <div className="lp-supervisor-inst">
            Department of Computer Science, COMSATS University Islamabad, Abbottabad Campus
          </div>
        </div>
      </section>

      {/* ─────────────── FINAL CTA ─────────────── */}
      <section className="lp-final">
        <h2 className="lp-final-title">Ready to run your business differently?</h2>
        <p className="lp-final-sub">Join SmartBiz AI — no spreadsheets, no guesswork, just answers.</p>
        <div className="lp-final-ctas">
          <button className="lp-btn lp-btn-filled lp-btn-lg" onClick={() => navigate('/signup')}>Create Account</button>
          <button className="lp-btn lp-btn-ghost lp-btn-lg" onClick={() => navigate('/login')}>Log In</button>
        </div>
      </section>

      {/* ─────────────── FOOTER ─────────────── */}
      <footer className="lp-footer">
        <div className="lp-footer-top">
          <div className="lp-footer-brand">
            <HexLogo gradId="lpHexFoot" size={24} />
            <span className="lp-brand-name" style={{ fontSize: 18 }}>SmartBiz AI</span>
            <span className="lp-footer-tag">· An Intelligent ERP for Pakistani SMEs</span>
          </div>
          <div className="lp-footer-links">
            <a onClick={() => navigate('/login')} role="button" tabIndex={0}>Log In</a>
            <a onClick={() => navigate('/signup')} role="button" tabIndex={0}>Sign Up</a>
          </div>
        </div>
        <div className="lp-footer-copy">
          © 2026 SmartBiz AI · COMSATS University Islamabad, Abbottabad Campus ·
          Final Year Project — Bachelor of Science in Computer Science
        </div>
      </footer>
    </div>
  );
}
