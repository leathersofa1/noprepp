const { useEffect, useState } = React;
const {
  STEP_META,
  REVIEW_LANES,
  parseBudgetValue,
  toTitleCase,
  getReviewLane,
  getProposalStatusTone,
  toPreferenceLabel,
  formatCurrency,
  truncateText,
  api,
} = window.NOPREPP_RUNTIME;

function Header({ projectName, skillLevel, budgetLabel, versionLabel, onOpenSettings }) {
  return (
    <div className="shell-header">
      <div className="brand-stack">
        <span className="brand-kicker">noprepp</span>
        <h1 className="brand-title">Project command center for routed AI work</h1>
        <p className="brand-subtitle">
          Shape the outcome, set the cost lane, and move between active tasks without losing routing context.
        </p>
      </div>
      <div className="header-tools">
        <div className="tool-pill">{projectName || "No active project yet"}</div>
        <div className="tool-pill budget-pill">{budgetLabel}</div>
        <div className="tool-pill skill-pill">{toTitleCase(skillLevel)}</div>
        <div className="tool-pill">{versionLabel}</div>
        <a className="settings-button" href="/onboarding#examples">Examples</a>
        <a className="settings-button" href="/onboarding">Tips &amp; onboarding</a>
        <button className="settings-button" onClick={onOpenSettings}>Open Settings</button>
      </div>
    </div>
  );
}

function StepRibbon({ view }) {
  const currentIndex = window.NOPREPP_RUNTIME.STEP_ORDER.indexOf(view);

  return (
    <div className="ribbon">
      {STEP_META.map((step, index) => {
        const stateClass = index < currentIndex ? "is-complete" : index === currentIndex ? "is-active" : "";
        return (
          <div key={step.id} className={`ribbon-step ${stateClass}`}>
            <div className="step-marker">{index + 1}</div>
            <div className="step-label">
              <strong>{step.label}</strong>
              <span>{step.note}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function TaskRepository({ projectName, executionResults, selectedTaskIndex, onNew }) {
  const tasks = (executionResults || []).map((task, index) => ({
    title: task.description,
    note: task.assigned_agent || task.verification_agent || "Execution task",
    status: task.status || "completed",
    index,
  }));

  return (
    <aside className="surface-panel left-rail">
      <div className="rail-heading">Task repository</div>
      <div className="rail-stack">
        <button className="rail-button is-highlight" onClick={onNew}>New Build</button>
        <div className="rail-note">
          {projectName || "No active project yet"}
        </div>
        {tasks.length === 0 && (
          <div className="repository-empty">
            Active and completed execution tasks appear here once a run starts. Proposal review stays in the main workspace until execution begins.
          </div>
        )}
        {tasks.map((task) => (
          <div
            key={task.index}
            className={`repository-item ${selectedTaskIndex === task.index ? "is-active" : ""}`}
          >
            <div className="repository-row">
              <strong>{task.title}</strong>
              <span>{task.status}</span>
            </div>
            <div className="repository-note">{truncateText(task.note, 90)}</div>
          </div>
        ))}
      </div>
      <div className="rail-note">
        Execution history lives here for now. When the backend memory and active-run index land, this same rail can expand into a true cross-task navigator.
      </div>
    </aside>
  );
}

function Tabs({ visible, activeTab, onChange }) {
  if (!visible) return null;
  return (
    <div className="tab-strip">
      {["build", "cost", "explain"].map((tab) => (
        <button
          key={tab}
          className={`tab-button ${activeTab === tab ? "is-active" : ""}`}
          onClick={() => onChange(tab)}
        >
          {toTitleCase(tab)}
        </button>
      ))}
    </div>
  );
}

function HeroCard({ title, summary, note }) {
  return (
    <div className="hero-card fade-in">
      <h3>{title}</h3>
      <strong>{summary}</strong>
      <p>{note}</p>
    </div>
  );
}

function ReviewControls({
  dialMode,
  setDialMode,
  budgetCap,
  setBudgetCap,
  selectedProposal,
  proposals,
  onApply,
  applying,
}) {
  const sliderValue = String(parseBudgetValue(budgetCap) || 75);
  const actualLow = selectedProposal?.estimated_cost_low || selectedProposal?.preview?.total_cost_low;
  const actualHigh = selectedProposal?.estimated_cost_high || selectedProposal?.preview?.total_cost_high;
  const activeLane = getReviewLane(dialMode);
  const proposalCount = proposals?.length || 0;

  return (
    <div className="planning-strip">
      <h4>Budget and routing controls</h4>
      <div className="review-control-grid">
        <div className="budget-field">
          <label htmlFor="budget-amount">Budget amount</label>
          <input
            className="budget-slider"
            id="budget-amount"
            type="range"
            min="10"
            max="250"
            step="5"
            value={sliderValue}
            onChange={(event) => setBudgetCap(event.target.value)}
          />
          <input
            type="number"
            min="0"
            step="0.01"
            value={budgetCap}
            onChange={(event) => setBudgetCap(event.target.value)}
            placeholder="Enter the cap manually"
          />
          <div className="helper-text">
            Set the working budget ceiling first. The active routing lane is <strong>{activeLane.label}</strong>.
          </div>
        </div>
        <div className="review-estimate">
          <span className="helper-text">Current proposal estimate</span>
          <strong>
            {actualLow != null && actualHigh != null
              ? `${formatCurrency(actualLow)} - ${formatCurrency(actualHigh)}`
              : "Generate proposal options"}
          </strong>
          <span className="helper-text">
            Cost only appears after the engine returns proposal options. Changing the lane does not re-run planning until you explicitly generate again.
          </span>
          <div className="button-row">
            <button className="primary-button" onClick={onApply} disabled={applying}>
              {applying ? <span className="loading-dot"><span></span><span></span><span></span></span> : "Generate proposal options"}
            </button>
          </div>
        </div>
      </div>
      <div className="lane-grid">
        {REVIEW_LANES.map((lane) => (
          <button
            key={lane.id}
            className={`lane-button ${dialMode === lane.id ? "is-active" : ""}`}
            onClick={() => setDialMode(lane.id)}
          >
            <strong>{lane.label}</strong>
            <span>{lane.description}</span>
          </button>
        ))}
      </div>
      <div className="helper-text">
        These four lanes use fixed routing profiles. Change the budget amount, choose a lane, then generate proposal options to compare how the engine would route the work. {proposalCount > 0 ? `${proposalCount} proposal option${proposalCount === 1 ? "" : "s"} currently loaded.` : ""}
      </div>
    </div>
  );
}

function RelevantProjectsPanel({ scanResults, parsedPlan, loading, error, onRefresh }) {
  const similarProjects = scanResults?.results || [];
  const libraries = scanResults?.libraries_found || [];
  const patterns = scanResults?.patterns_found || [];
  const hasProjects = similarProjects.length > 0;
  const hasServices = libraries.length > 0;
  const hasPatterns = patterns.length > 0;
  const plannerServiceNote = parsedPlan?.deployment_note || "";

  return (
    <div className="content-card">
      <h3>Relevant projects and build services</h3>
      <p className="helper-text" style={{marginBottom: "14px"}}>
        This scanner checks for similar public projects, common tools, and any service notes the planner flagged for the build.
      </p>
      <div className="button-row" style={{marginBottom: "14px"}}>
        <button className="secondary-button" onClick={onRefresh} disabled={loading}>
          {loading ? <span className="loading-dot"><span></span><span></span><span></span></span> : "Refresh relevant projects"}
        </button>
      </div>

      {error && <div className="status-banner error">{error}</div>}

      {plannerServiceNote && (
        <div className="status-banner warning">{plannerServiceNote}</div>
      )}

      {!hasProjects && !hasServices && !hasPatterns && !plannerServiceNote && !loading && (
        <div className="empty-state">
          No close matches were found yet. Try refreshing after parsing the planner response so the scanner can use task types from the reviewed plan.
        </div>
      )}

      {hasProjects && (
        <div className="reference-list" style={{marginBottom: "14px"}}>
          {similarProjects.map((project, index) => (
            <div key={`${project.url || project.repo_name || "project"}-${index}`} className="reference-card">
              <strong>{project.owner ? `${project.owner}/` : ""}{project.repo_name || "Unnamed project"}</strong>
              <p>{project.description || "No description available."}</p>
              <div className="reference-meta">
                {project.language && <span className="small-chip">{project.language}</span>}
                {project.stars != null && <span className="status-chip">{project.stars} stars</span>}
                {project.relevance_reason && <span className="status-chip success">{project.relevance_reason}</span>}
              </div>
              {project.url && (
                <div className="button-row">
                  <a className="secondary-button" href={project.url} target="_blank" rel="noreferrer">Open repository</a>
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {(hasServices || hasPatterns) && (
        <div className="relevant-grid">
          <div className="reference-card">
            <strong>Suggested tools and services</strong>
            {hasServices ? (
              <div className="reference-list">
                {libraries.map((library, index) => (
                  <div key={`${library.name || "library"}-${index}`} className="history-item">
                    <strong style={{display:"block", color:"var(--ink)", marginBottom:"4px"}}>{library.name}</strong>
                    <span>
                      {[library.category, library.language].filter(Boolean).join(" · ") || "Suggested for this build"}
                      {library.description ? ` · ${library.description}` : ""}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="empty-state">No extra tool suggestions returned.</p>
            )}
          </div>

          <div className="reference-card">
            <strong>Common patterns from similar builds</strong>
            {hasPatterns ? (
              <div className="risk-list">
                {patterns.map((pattern, index) => (
                  <div key={`${pattern}-${index}`} className="risk-item">{pattern}</div>
                ))}
              </div>
            ) : (
              <p className="empty-state">No pattern recommendations returned yet.</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function ClarificationPanel({ clarification, userRequest, onChangeUserRequest, onSubmitClarification, loading, onCheckRelevantProjects, checkingRelevantProjects }) {
  return (
    <div className="content-card">
      <h3>Clarify request</h3>
      <p className="helper-text" style={{marginBottom: "14px"}}>
        The engine needs one more pass before it can generate proposal options. Answer the question below, then resend the request.
      </p>
      <div className="status-banner warning">{clarification}</div>
      <textarea
        className="response-input"
        value={userRequest}
        onChange={(event) => onChangeUserRequest(event.target.value)}
        placeholder="Add the missing details here, then reply to the clarification."
      />
      <div className="button-row" style={{marginTop: "14px"}}>
        <button className="primary-button" onClick={onSubmitClarification} disabled={loading || !userRequest.trim()}>
          {loading ? <span className="loading-dot"><span></span><span></span><span></span></span> : "Reply to clarification"}
        </button>
        <button className="secondary-button" onClick={onCheckRelevantProjects} disabled={checkingRelevantProjects}>
          {checkingRelevantProjects ? <span className="loading-dot"><span></span><span></span><span></span></span> : "Check relevant projects"}
        </button>
      </div>
      <div className="helper-text" style={{marginTop: "12px"}}>
        Relevant projects can help before and during proposal selection.
      </div>
    </div>
  );
}

function ProposalReviewPanel({ proposals, selectedProposalId, recommendedProposalId, onSelectProposal }) {
  const readyCount = proposals.filter((proposal) => proposal.status === "ready").length;

  return (
    <div className="content-card">
      <h3>Select proposal</h3>
      <p className="helper-text" style={{marginBottom: "14px"}}>
        The engine now proposes multiple routed plans. Review the recommended option first, then switch lanes if you want to trade cost, quality, or speed differently.
      </p>
      <div className="status-banner info">
        Recommended proposal selection stays inside Review. Relevant projects become available after at least one proposal is ready.
      </div>
      <div className="proposal-grid">
        {proposals.map((proposal) => {
          const isSelected = proposal.proposal_id === selectedProposalId;
          return (
            <button
              key={proposal.proposal_id}
              className={`proposal-card ${isSelected ? "is-selected" : ""}`}
              onClick={() => onSelectProposal(proposal.proposal_id)}
            >
              <div className="proposal-card-header">
                <div>
                  <h4 className="proposal-card-title">{proposal.label}</h4>
                  <div className="task-detail-row">
                    <span className={`status-chip ${getProposalStatusTone(proposal.status)}`}>
                      {proposal.status.replace(/_/g, " ")}
                    </span>
                    {proposal.proposal_id === selectedProposalId && <span className="small-chip">Selected</span>}
                    {proposal.proposal_id === recommendedProposalId && <span className="agent-chip">Recommended proposal</span>}
                  </div>
                </div>
                <span className="status-chip">{formatCurrency(proposal.estimated_cost_low || 0)} - {formatCurrency(proposal.estimated_cost_high || 0)}</span>
              </div>
              <p>{proposal.plan?.project_summary || proposal.clarification || proposal.error || "No plan summary returned yet."}</p>
              <div className="task-detail-row">
                <span className="agent-chip">{proposal.preview?.total_tasks || proposal.plan?.tasks?.length || 0} tasks</span>
                <span className="agent-chip">{formatCurrency(proposal.brain_cost_usd || 0)} planning cost</span>
              </div>
            </button>
          );
        })}
      </div>
      <div className="helper-text" style={{marginTop: "14px"}}>
        {readyCount > 0
          ? `${readyCount} proposal option${readyCount === 1 ? "" : "s"} ready for approval.`
          : "No proposal is ready yet. Adjust the request or budget lane and generate again."}
      </div>
    </div>
  );
}

function InputWorkspace({
  value,
  onChange,
  onSubmit,
  loading,
  error,
}) {
  return (
    <div className="fade-in">
      <HeroCard
        title="Define"
        summary="Describe the result, not the tooling."
        note="NOPREPP will decompose the work, choose the right agents, and surface the tradeoffs before anything runs."
      />

      {error && <div className="status-banner error">{error}</div>}

      <div className="content-card">
        <h3>What do you want to build?</h3>
        <div className="input-shell">
          <textarea
            value={value}
            onChange={(e) => onChange(e.target.value)}
            placeholder="Example: Build a lightweight booking app for my tutoring business with Stripe payments, calendar sync, and reminder emails."
          />
          <div className="helper-text">
            Plain language is enough. Focus on the user outcome, constraints, and what success looks like.
          </div>
          <div className="button-row">
            <button className="primary-button" onClick={onSubmit} disabled={!value.trim() || loading}>
              {loading ? <span className="loading-dot"><span></span><span></span><span></span></span> : "Create plan"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

function PlanWorkspace({
  userRequest,
  onChangeUserRequest,
  dialMode,
  setDialMode,
  budgetCap,
  setBudgetCap,
  proposals,
  recommendedProposalId,
  selectedProposalId,
  onSelectProposal,
  clarification,
  planningLoading,
  onGenerateProposals,
  onCheckRelevantProjects,
  checkingRelevantProjects,
  scanResults,
  scanError,
  showRelevantProjects,
  onPlanApproved,
  selectedTaskIndex,
  setSelectedTaskIndex,
  planningError,
}) {
  const selectedProposal = proposals.find((proposal) => proposal.proposal_id === selectedProposalId) || null;
  const parsedPlan = selectedProposal?.plan || null;
  const preview = selectedProposal?.preview || null;
  const readyProposals = proposals.filter((proposal) => proposal.status === "ready");

  return (
    <div className="fade-in">
      <HeroCard
        title="Review"
        summary="Compare proposals before approving a build path."
        note="Review stays proposal-first: compare routed options, inspect risks, then approve the one you want to run."
      />

      {planningError && <div className="status-banner error">{planningError}</div>}

      <ReviewControls
        dialMode={dialMode}
        setDialMode={setDialMode}
        budgetCap={budgetCap}
        setBudgetCap={setBudgetCap}
        selectedProposal={selectedProposal}
        proposals={proposals}
        onApply={onGenerateProposals}
        applying={planningLoading}
      />

      {clarification && (
        <ClarificationPanel
          clarification={clarification}
          userRequest={userRequest}
          onChangeUserRequest={onChangeUserRequest}
          onSubmitClarification={onGenerateProposals}
          loading={planningLoading}
          onCheckRelevantProjects={onCheckRelevantProjects}
          checkingRelevantProjects={checkingRelevantProjects}
        />
      )}

      {proposals.length > 0 && (
        <ProposalReviewPanel
          proposals={proposals}
          selectedProposalId={selectedProposalId}
          recommendedProposalId={recommendedProposalId}
          onSelectProposal={onSelectProposal}
        />
      )}

      {showRelevantProjects && (
        <RelevantProjectsPanel
          scanResults={scanResults}
          parsedPlan={selectedProposal?.plan || { deployment_note: clarification }}
          loading={checkingRelevantProjects}
          error={scanError}
          onRefresh={onCheckRelevantProjects}
        />
      )}

      {selectedProposal && (
        <>
          <div className="content-card">
            <h3>Selected proposal</h3>
            <strong style={{display:"block", fontSize:"24px", marginBottom:"8px"}}>{selectedProposal.label}</strong>
            <p className="helper-text" style={{marginBottom: "14px"}}>
              {selectedProposal.status === "ready"
                ? "This proposal is ready for approval and execution."
                : selectedProposal.status === "clarification_needed"
                  ? selectedProposal.clarification || "More detail is required before approval."
                  : selectedProposal.error || "This proposal could not be generated cleanly."}
            </p>
            <div className="button-row">
              <button
                className="secondary-button"
                onClick={onCheckRelevantProjects}
                disabled={checkingRelevantProjects}
              >
                {checkingRelevantProjects ? <span className="loading-dot"><span></span><span></span><span></span></span> : "Check relevant projects"}
              </button>
            </div>
          </div>

          {selectedProposal.status === "ready" && (
            <div className="content-card">
              <h3>Review selected proposal</h3>
              <strong style={{display:"block", fontSize:"24px", marginBottom:"8px"}}>{preview?.plan_summary || "No preview available yet."}</strong>
              <p>{parsedPlan?.project_summary || "Project summary unavailable."}</p>
              {parsedPlan?.deployment_note && (
                <div className="status-banner warning" style={{marginTop:"16px"}}>
                  {parsedPlan.deployment_note}
                </div>
              )}
            </div>
          )}

          {preview && (
            <div className="content-card">
              <h3>Task routing</h3>
              <div className="card-grid">
                {(preview.tasks || []).map((task) => (
                  <div
                    key={task.task_index}
                    className={`task-card ${selectedTaskIndex === task.task_index ? "is-selected" : ""}`}
                    onClick={() => setSelectedTaskIndex(task.task_index)}
                  >
                    <div className="task-card-header">
                      <div>
                        <h4 className="task-card-title">{task.description}</h4>
                        <div className="task-detail-row">
                          <span className="agent-chip">{task.assigned_agent_name}</span>
                          <span className="small-chip">{toTitleCase(task.task_type)}</span>
                        </div>
                      </div>
                      {task.risk_flag ? <span className="status-chip warning">Risk</span> : <span className="status-chip success">Ready</span>}
                    </div>
                    <p>{task.reasoning}</p>
                    <div className="task-detail-row">
                      <span className="status-chip">{formatCurrency(task.estimated_cost_low)} - {formatCurrency(task.estimated_cost_high)}</span>
                      <span className="status-chip">{Math.round((task.capability_match || 0) * 100)}% fit</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {preview && (
            <div className="content-card">
              <h3>Approval gate</h3>
              <div className="metric-grid">
                <div className="mini-card">
                  <span className="helper-text">Low estimate</span>
                  <strong>{formatCurrency(selectedProposal.estimated_cost_low || preview.total_cost_low)}</strong>
                </div>
                <div className="mini-card">
                  <span className="helper-text">High estimate</span>
                  <strong>{formatCurrency(selectedProposal.estimated_cost_high || preview.total_cost_high)}</strong>
                </div>
                <div className="mini-card">
                  <span className="helper-text">Unique agents</span>
                  <strong>{preview.unique_agents}</strong>
                </div>
              </div>
              <div className="button-row" style={{marginTop:"16px"}}>
                <button className="primary-button" onClick={() => onPlanApproved(selectedProposal, scanResults)} disabled={selectedProposal.status !== "ready"}>
                  Approve and continue
                </button>
                <button className="secondary-button" onClick={onGenerateProposals} disabled={planningLoading}>
                  Refresh proposal options
                </button>
              </div>
            </div>
          )}

          {preview?.risk_warnings && preview.risk_warnings.length > 0 && (
            <div className="content-card">
              <h3>Risk warnings</h3>
              <div className="risk-list">
                {preview.risk_warnings.map((warning, index) => (
                  <div key={index} className="risk-item warning">{warning}</div>
                ))}
              </div>
            </div>
          )}

          {readyProposals.length === 0 && (
            <div className="content-card">
              <h3>No ready proposal yet</h3>
              <p>The engine still needs more detail before anything can be approved.</p>
            </div>
          )}
        </>
      )}
    </div>
  );
}

function ExecutionWorkspace({
  plan,
  preview,
  userRequest,
  projectId,
  userId,
  budgetCap,
  onComplete,
  selectedTaskIndex,
  setSelectedTaskIndex,
}) {
  const tasks = plan?.tasks || [];
  const [showManualFallback, setShowManualFallback] = useState(false);
  const [autoRunning, setAutoRunning] = useState(false);
  const [autoError, setAutoError] = useState("");
  const [manualIndex, setManualIndex] = useState(0);
  const [manualResults, setManualResults] = useState([]);
  const [taskPromptData, setTaskPromptData] = useState(null);
  const [taskResponse, setTaskResponse] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (tasks.length > 0) {
      setSelectedTaskIndex(0);
      loadTaskPrompt(0);
    }
  }, [plan]);

  async function loadTaskPrompt(index) {
    const task = tasks[index];
    if (!task) return;

    const previousContext = manualResults
      .map((result, idx) => `Task ${idx + 1}: ${tasks[idx]?.description}\n${truncateText(result.output, 1500)}`)
      .join("\n\n");

    const planSummary = [
      plan?.project_summary ? `Project: ${plan.project_summary}` : null,
      "Tasks in this project:",
      ...(tasks || []).map((item, idx) => `${idx + 1}. [${item.task_type}] ${item.description}${idx === index ? " <- current" : ""}`),
    ].filter(Boolean).join("\n");

    try {
      const data = await api.post("/api/brain/task-prompt", {
        task_description: task.description,
        task_type: task.task_type,
        agent_id: task.recommended_agent,
        task_context: previousContext,
        user_original_request: userRequest,
        plan_summary: planSummary,
      });
      setTaskPromptData(data);
    } catch (err) {
      setTaskPromptData({
        prompt: "Could not generate the prompt for this task.",
        instructions: ["Use the task description directly as a fallback."],
      });
    }
    setTaskResponse("");
  }

  async function handleAutoRun() {
    if (!plan || !projectId || !userId) return;
    setAutoRunning(true);
    setAutoError("");
    try {
      const data = await api.post("/api/execute", {
        plan,
        project_id: projectId,
        user_id: userId,
        budget_cap: parseBudgetValue(budgetCap),
      });
      const normalized = (data.tasks || []).map((task) => ({
        description: task.description,
        assigned_agent: task.assigned_agent,
        status: task.status,
        output: task.output || "",
        error: task.error || "",
        cost_usd: task.cost_usd || 0,
        confidence_score: task.confidence_score || 0,
        verification_status: task.verification_status || "",
        verification_agent: task.verification_agent || "",
        verification_notes: task.verification_notes || [],
        verification_cost_usd: task.verification_cost_usd || 0,
      }));
      onComplete(normalized, data);
    } catch (err) {
      setAutoError(err.message || "Automatic execution failed.");
      setShowManualFallback(true);
    } finally {
      setAutoRunning(false);
    }
  }

  async function copyTaskPrompt() {
    if (!taskPromptData?.prompt) return;
    try {
      await navigator.clipboard.writeText(taskPromptData.prompt);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch (err) {}
  }

  function submitManualResult() {
    if (!taskResponse.trim()) return;
    const task = tasks[manualIndex];
    const nextResults = manualResults.concat({
      description: task.description,
      assigned_agent: task.recommended_agent,
      status: "completed",
      output: taskResponse.trim(),
      error: "",
      cost_usd: task.estimated_cost || 0,
      confidence_score: preview?.tasks?.[manualIndex]?.capability_match || 0,
    });
    setManualResults(nextResults);

    if (manualIndex + 1 < tasks.length) {
      const nextIndex = manualIndex + 1;
      setManualIndex(nextIndex);
      setSelectedTaskIndex(nextIndex);
      loadTaskPrompt(nextIndex);
    } else {
      onComplete(nextResults, null);
    }
  }

  const currentTask = tasks[manualIndex] || null;
  const manualProgress = tasks.length > 0 ? (manualResults.length / tasks.length) * 100 : 0;

  return (
    <div className="fade-in">
      <HeroCard
        title="Run"
        summary="Run the approved proposal first, then fall back only if execution cannot continue."
        note="The backend now owns dispatch and verification. Manual relay stays available as an advanced fallback when a task cannot run automatically."
      />

      <div className="content-card">
        <h3>Approved execution path</h3>
        {autoError && <div className="status-banner error">{autoError}</div>}
        <div className="metric-grid">
          <div className="mini-card">
            <span className="helper-text">Tasks in run</span>
            <strong>{tasks.length}</strong>
          </div>
          <div className="mini-card">
            <span className="helper-text">Selected lane</span>
            <strong>{toPreferenceLabel(preview?.weight_mode || "balanced")}</strong>
          </div>
          <div className="mini-card">
            <span className="helper-text">Verification status</span>
            <strong>Pass / Flag / Fail</strong>
          </div>
        </div>
        <div className="button-row" style={{marginTop:"16px"}}>
          <button className="primary-button" onClick={handleAutoRun} disabled={autoRunning}>
            {autoRunning ? <span className="loading-dot"><span></span><span></span><span></span></span> : "Run approved proposal"}
          </button>
          <button className="secondary-button" onClick={() => setShowManualFallback((current) => !current)}>
            {showManualFallback ? "Hide guided fallback" : "Open guided fallback"}
          </button>
        </div>
        <p className="helper-text" style={{marginTop:"12px"}}>
          Automatic execution is the default. Guided fallback is for blocked runs, unavailable keys, or operator intervention.
        </p>
      </div>

      <div className="content-card">
        <h3>Verification status</h3>
        <div className="verification-list">
          <div className="verification-item">
            Each completed task returns a verification verdict from the backend: <strong>pass</strong>, <strong>flag</strong>, or <strong>fail</strong>.
          </div>
          <div className="verification-item">
            Flagged outputs stay visible in downstream context so the user can see where quality concerns propagated.
          </div>
        </div>
      </div>

      {showManualFallback && currentTask && (
        <>
          <div className="content-card">
            <h3>Guided fallback progress</h3>
            <strong style={{display:"block", fontSize:"24px", marginBottom:"6px"}}>{currentTask.description}</strong>
            <p>Assigned agent: {currentTask.recommended_agent}</p>
            <div className="progress-track">
              <div className="progress-fill" style={{width: `${manualProgress}%`}}></div>
            </div>
            <p className="helper-text">{manualResults.length} of {tasks.length} tasks completed</p>
          </div>

          <div className="content-card">
            <h3>Prompt for the selected task</h3>
            {taskPromptData && (
              <>
                <div className="button-row" style={{marginBottom:"14px"}}>
                  <button className="secondary-button" onClick={copyTaskPrompt}>{copied ? "Copied" : "Copy task prompt"}</button>
                </div>
                <div className="prompt-box">{taskPromptData.prompt}</div>
              </>
            )}
          </div>

          <div className="content-card">
            <h3>Paste the result</h3>
            <textarea
              className="response-input"
              value={taskResponse}
              onChange={(e) => setTaskResponse(e.target.value)}
              placeholder="Paste the response from the assigned AI here, then advance to the next task."
            />
            <div className="button-row">
              <button className="primary-button" onClick={submitManualResult}>Store result and continue</button>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

function CostWorkspace({ preview, budgetEstimate, executionSummary, executionResults }) {
  const estimatedLow = preview?.total_cost_low || budgetEstimate?.total_low || 0;
  const estimatedHigh = preview?.total_cost_high || budgetEstimate?.total_high || 0;
  const actual = executionSummary?.total_cost_usd || executionSummary?.savings_summary?.actual_cost || 0;
  const savings = executionSummary?.savings_summary || null;
  const estimatedSpend = actual || estimatedHigh;
  const denominator = estimatedHigh || 1;
  const ratio = Math.min(100, denominator > 0 ? (estimatedSpend / denominator) * 100 : 0);

  return (
    <div className="fade-in">
      <HeroCard
        title="Cost"
        summary="Cost remains a first-class signal, not an afterthought."
        note="Budget estimates, actual spend, and savings stay visible while the work is moving."
      />

      <div className="content-card">
        <h3>Budget pulse</h3>
        <div className="metric-grid">
          <div className="mini-card">
            <span className="helper-text">Estimate low</span>
            <strong>{formatCurrency(estimatedLow)}</strong>
          </div>
          <div className="mini-card">
            <span className="helper-text">Estimate high</span>
            <strong>{formatCurrency(estimatedHigh)}</strong>
          </div>
          <div className="mini-card">
            <span className="helper-text">Current spend</span>
            <strong>{formatCurrency(estimatedSpend)}</strong>
          </div>
        </div>
        <div className="progress-track">
          <div className="progress-fill" style={{width: `${ratio}%`}}></div>
        </div>
        <p className="helper-text">This bar compares current spend against the current plan envelope.</p>
      </div>

      {(executionResults || []).length > 0 && (
        <div className="content-card">
          <h3>Per-task spend</h3>
          <div className="history-list">
            {executionResults.map((result, index) => (
              <div key={index} className="history-item">
                <strong style={{display:"block", color:"var(--ink)", marginBottom:"4px"}}>{result.description}</strong>
                <span>{result.assigned_agent || "Unknown agent"} · {formatCurrency(result.cost_usd || 0)} · Verification {result.verification_status || "pending"}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {savings && (
        <div className="content-card">
          <h3>Savings summary</h3>
          <div className="metric-grid">
            <div className="mini-card">
              <span className="helper-text">Actual cost</span>
              <strong>{formatCurrency(savings.actual_cost)}</strong>
            </div>
            <div className="mini-card">
              <span className="helper-text">Single-agent estimate</span>
              <strong>{formatCurrency(savings.single_agent_cost)}</strong>
            </div>
            <div className="mini-card">
              <span className="helper-text">Savings</span>
              <strong>{formatCurrency(savings.savings_vs_expensive)}</strong>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function ExplainWorkspace({ plan, dialMode, selectedTaskIndex }) {
  const [loading, setLoading] = useState(false);
  const [planExplanation, setPlanExplanation] = useState(null);
  const [rankingExplanation, setRankingExplanation] = useState(null);
  const [error, setError] = useState("");

  const activeTask = plan?.tasks?.[selectedTaskIndex] || null;

  async function loadExplanations() {
    if (!plan || !activeTask) return;
    setLoading(true);
    setError("");
    try {
      const [planData, rankingData] = await Promise.all([
        api.post("/api/explain/plan", {
          tasks: plan.tasks,
          weight_mode: dialMode,
        }),
        api.post("/api/explain/ranking", {
          task_type: activeTask.task_type,
          mode: dialMode,
          top_n: 3,
        }),
      ]);

      setPlanExplanation(planData);
      setRankingExplanation(rankingData);
    } catch (err) {
      setError(err.message || "Could not load the explanation.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="fade-in">
      <HeroCard
        title="Explain"
        summary="Routing logic is visible while the decision still matters."
        note="This surface supports one of NOPREPP's strongest differentiators: explain the chosen agent, the alternatives, and the dial tradeoff in plain language."
      />

      {!plan && (
        <div className="content-card">
          <h3>No plan yet</h3>
          <p>Create and preview a plan first to unlock the explain surface.</p>
        </div>
      )}

      {plan && (
        <div className="content-card">
          <h3>Routing explanation</h3>
          <div className="button-row">
            <button className="primary-button" onClick={loadExplanations} disabled={loading}>
              {loading ? <span className="loading-dot"><span></span><span></span><span></span></span> : "Explain selected routing"}
            </button>
          </div>
          {error && <div className="status-banner error" style={{marginTop:"14px"}}>{error}</div>}
        </div>
      )}

      {planExplanation && (
        <div className="content-card">
          <h3>Plan reasoning</h3>
          <div className="history-list">
            {planExplanation.summary && <div className="history-item">{planExplanation.summary}</div>}
            {planExplanation.task_explanations && planExplanation.task_explanations.map((item, index) => (
              <div key={index} className="history-item">
                <strong style={{display:"block", color:"var(--ink)", marginBottom:"4px"}}>{item.task_description || `Task ${index + 1}`}</strong>
                <span>{item.reasoning || item.explanation || "No explanation returned."}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {rankingExplanation && (
        <div className="content-card">
          <h3>Chosen agent and alternatives</h3>
          <div className="metric-grid">
            <div className="mini-card">
              <span className="helper-text">Chosen</span>
              <strong>{rankingExplanation.chosen_agent?.display_name || "Unavailable"}</strong>
            </div>
            <div className="mini-card">
              <span className="helper-text">Mode</span>
              <strong>{toTitleCase(rankingExplanation.mode)}</strong>
            </div>
            <div className="mini-card">
              <span className="helper-text">Score</span>
              <strong>{(rankingExplanation.chosen_agent?.combined_score || 0).toFixed(2)}</strong>
            </div>
          </div>
          <div className="risk-list">
            <div className="risk-item">{rankingExplanation.reasoning}</div>
            {(rankingExplanation.alternatives || []).map((alt, index) => (
              <div key={index} className="risk-item">
                <strong style={{display:"block", color:"var(--ink)", marginBottom:"4px"}}>{alt.display_name}</strong>
                <span>{alt.tradeoffs}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function CompletionWorkspace({ projectName, projectId, executionResults, executionSummary, onNew }) {
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState("");

  async function handleExportArtifacts() {
    if (!projectId) return;
    setExporting(true);
    setExportError("");
    try {
      const response = await fetch(`/api/projects/${projectId}/export`);
      if (!response.ok) {
        let detail = "Could not export project artifacts.";
        try {
          const payload = await response.json();
          detail = payload.detail || detail;
        } catch (err) {}
        throw new Error(detail);
      }

      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      const safeName = (projectName || "project")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-+|-+$/g, "") || "project";
      anchor.href = url;
      anchor.download = `${safeName}_export.zip`;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setExportError(err.message || "Could not export project artifacts.");
    } finally {
      setExporting(false);
    }
  }

  return (
    <div className="fade-in">
      <HeroCard
        title="Deliver"
        summary={`Outputs ready for ${projectName || "this build"}.`}
        note="Outputs, savings, and next steps should land in one place instead of being scattered across the workflow."
      />

      {executionSummary && (
        <div className="content-card">
          <h3>Execution summary</h3>
          <div className="metric-grid">
            <div className="mini-card">
              <span className="helper-text">Total cost</span>
              <strong>{formatCurrency(executionSummary.total_cost_usd || executionSummary.savings_summary?.actual_cost || 0)}</strong>
            </div>
            <div className="mini-card">
              <span className="helper-text">Input tokens</span>
              <strong>{executionSummary.total_input_tokens || 0}</strong>
            </div>
            <div className="mini-card">
              <span className="helper-text">Output tokens</span>
              <strong>{executionSummary.total_output_tokens || 0}</strong>
            </div>
          </div>
        </div>
      )}

      <div className="content-card">
        <h3>Stored outputs</h3>
        <div className="stacked-output">
          {(executionResults || []).map((result, index) => (
            <div key={index} className="output-item">
              <strong style={{display:"block", color:"var(--ink)", marginBottom:"4px"}}>{result.description}</strong>
              <div className="task-detail-row">
                <span className={`status-chip ${result.status === "completed" ? "success" : result.error ? "danger" : ""}`}>{result.status || "completed"}</span>
                <span className="agent-chip">{result.assigned_agent || "Manual result"}</span>
                {result.verification_status && <span className={`status-chip ${result.verification_status === "pass" ? "success" : result.verification_status === "flag" ? "warning" : "danger"}`}>Verification {result.verification_status}</span>}
              </div>
              {result.verification_notes && result.verification_notes.length > 0 && (
                <div className="verification-list">
                  {result.verification_notes.map((note, noteIndex) => (
                    <div key={noteIndex} className="verification-item">{note}</div>
                  ))}
                </div>
              )}
              <pre>{truncateText(result.output || result.error || "No output captured.", 1400)}</pre>
            </div>
          ))}
        </div>
      </div>

      <div className="button-row">
        <button
          className="secondary-button"
          onClick={handleExportArtifacts}
          disabled={!projectId || exporting}
        >
          {exporting ? "Preparing export..." : "Download project artifacts"}
        </button>
        <button className="primary-button" onClick={onNew}>Start another build</button>
      </div>
      {exportError && (
        <div className="status-banner error" style={{marginTop:"14px"}}>
          {exportError}
        </div>
      )}
    </div>
  );
}

function InsightRail({ view, preview, plan, selectedTaskIndex, executionResults, executionSummary }) {
  const selectedPreviewTask = preview?.tasks?.[selectedTaskIndex] || null;
  const selectedPlanTask = plan?.tasks?.[selectedTaskIndex] || null;
  const currentResult = executionResults?.[selectedTaskIndex] || null;
  const budgetRatioBase = executionSummary?.total_cost_usd || preview?.total_cost_high || 0;
  const budgetRatio = preview?.total_cost_high ? Math.min(100, (budgetRatioBase / preview.total_cost_high) * 100) : 0;

  return (
    <aside className="surface-panel insight-rail">
      <div className="insight-card">
        <h3>Selected task</h3>
        <strong>{selectedPreviewTask?.description || selectedPlanTask?.description || "No task selected yet"}</strong>
        <p>{selectedPreviewTask?.reasoning || "The right rail updates with the current task, why it was chosen, and the next useful action."}</p>
      </div>

      <div className="insight-card">
        <h3>Budget state</h3>
        <strong>{preview ? `${formatCurrency(preview.total_cost_low)} - ${formatCurrency(preview.total_cost_high)}` : "No plan estimate yet"}</strong>
        <div className="progress-track">
          <div className="progress-fill" style={{width: `${budgetRatio}%`}}></div>
        </div>
        <p>{preview ? `${preview.unique_agents} unique agents in the current plan.` : "Cost becomes visible as soon as a plan is parsed."}</p>
      </div>

      <div className="insight-card">
        <h3>Why this agent</h3>
        <strong>{selectedPreviewTask?.assigned_agent_name || selectedPlanTask?.recommended_agent || "Pending plan"}</strong>
        <p>{selectedPreviewTask?.reasoning || "Explain mode gives deeper comparisons once a plan is available."}</p>
        {currentResult?.verification_status && (
          <div className="fallback-list">
            <div className="fallback-item">Verification status: {currentResult.verification_status}</div>
            {currentResult.verification_agent && <div className="fallback-item">Verifier: {currentResult.verification_agent}</div>}
          </div>
        )}
        {selectedPreviewTask?.fallback_agents?.length > 0 && (
          <div className="fallback-list">
            {selectedPreviewTask.fallback_agents.map((fallback, index) => (
              <div key={index} className="fallback-item">Fallback: {fallback}</div>
            ))}
          </div>
        )}
      </div>

      <div className="insight-card">
        <h3>Next action</h3>
        <strong>
          {view === "input" && "Describe the build clearly."}
          {view === "plan" && "Compare proposals, then inspect tasks, costs, and risks."}
          {view === "execute" && "Run the approved proposal or open guided fallback."}
          {view === "complete" && "Review the outputs and savings summary."}
        </strong>
        <p>{currentResult?.status === "completed" ? "The selected task already has a stored result." : "The workspace keeps the next decision visible so the user does not get lost."}</p>
      </div>
    </aside>
  );
}

function SettingsDrawer({
  open,
  skillLevel,
  setSkillLevel,
  userId,
  projectId,
  onClose,
}) {
  const [profiles, setProfiles] = useState({});
  const [agents, setAgents] = useState([]);
  const [rules, setRules] = useState([]);
  const [error, setError] = useState("");
  const [dialMode, setDialMode] = useState("balanced");
  const [ruleFitnessOverride, setRuleFitnessOverride] = useState(null);
  const [ruleFitnessSaving, setRuleFitnessSaving] = useState(false);

  useEffect(() => {
    if (!open) return;
    setError("");

    const dialPromise = projectId
      ? api.get(`/api/projects/${projectId}/dial`).catch(() => null)
      : Promise.resolve(null);

    Promise.all([
      api.get("/api/profiles").catch(() => ({})),
      api.get("/api/agents").catch(() => ([])),
      api.get("/api/rules/list").catch(() => ({ rules: [] })),
      dialPromise,
    ])
      .then(([profileData, agentData, ruleData, dialData]) => {
        setProfiles(profileData || {});
        setAgents(Array.isArray(agentData) ? agentData : (agentData.agents || []));
        setRules(Array.isArray(ruleData?.rules) ? ruleData.rules : []);
        if (dialData && typeof dialData === "object") {
          setDialMode(dialData.mode || "balanced");
          if (Object.prototype.hasOwnProperty.call(dialData, "rule_fitness_tracking_enabled")) {
            setRuleFitnessOverride(dialData.rule_fitness_tracking_enabled);
          } else {
            setRuleFitnessOverride(null);
          }
        } else {
          setDialMode("balanced");
          setRuleFitnessOverride(null);
        }
      })
      .catch((err) => setError(err.message || "Could not load settings data."));
  }, [open, projectId]);

  async function handleLevelChange(nextLevel) {
    setSkillLevel(nextLevel);
    localStorage.setItem("noprepp_skill_level", nextLevel);
    if (!userId) return;
    try {
      await api.put(`/api/users/${userId}/level`, { new_level: nextLevel });
    } catch (err) {}
  }

  async function handleRuleFitnessChange(nextOverride) {
    setRuleFitnessOverride(nextOverride);
    if (!projectId) return;

    setRuleFitnessSaving(true);
    try {
      const response = await api.put(`/api/projects/${projectId}/dial`, {
        rule_fitness_tracking_enabled: nextOverride,
      });
      if (response?.mode) {
        setDialMode(response.mode);
      }
      if (Object.prototype.hasOwnProperty.call(response || {}, "rule_fitness_tracking_enabled")) {
        setRuleFitnessOverride(response.rule_fitness_tracking_enabled);
      } else {
        setRuleFitnessOverride(null);
      }
    } catch (err) {
      setError(err.message || "Could not update rule fitness tracking.");
    } finally {
      setRuleFitnessSaving(false);
    }
  }

  function ruleFitnessHelperText() {
    const mode = ["budget", "balanced", "quality", "speed", "custom"].includes(dialMode)
      ? dialMode
      : "balanced";
    if (ruleFitnessOverride === true) {
      return "Currently: Full tracking enabled (manual override).";
    }
    if (ruleFitnessOverride === false) {
      return "Currently: Passive tracking only (manual override).";
    }
    if (mode === "quality") {
      return "Currently: Full tracking (quality mode default).";
    }
    return `Currently: Passive tracking (${mode} mode default).`;
  }

  function getRuleTierLabel(tier) {
    if (tier === "tier1") return "Tier 1";
    if (tier === "learned") return "Learned";
    return "Tier 2";
  }

  function handleRuleToggle(ruleId, enabled, locked) {
    if (locked) return;
    setRules((prev) => prev.map((rule) => (
      rule.rule_id === ruleId ? { ...rule, enabled } : rule
    )));
    api.put(`/api/rules/${encodeURIComponent(ruleId)}/toggle`, { enabled })
      .catch((err) => setError(err.message || "Could not update rule state."));
  }

  if (!open) return null;

  const activeProfile = profiles?.[skillLevel] || null;

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <div className="settings-drawer fade-in" onClick={(event) => event.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <h3>Settings</h3>
            <p>Separate from Build, Cost, and Explain. This keeps project work clean.</p>
          </div>
          <button className="secondary-button" onClick={onClose}>Close</button>
        </div>

        {error && <div className="status-banner error">{error}</div>}

        <div className="drawer-section">
          <h4>Skill level</h4>
          <div className="level-grid">
            {["beginner", "intermediate", "advanced"].map((level) => (
              <button
                key={level}
                className={`mode-button ${skillLevel === level ? "is-active" : ""}`}
                onClick={() => handleLevelChange(level)}
              >
                {toTitleCase(level)}
              </button>
            ))}
          </div>
          {activeProfile && (
            <p className="helper-text" style={{marginTop:"12px"}}>
              Prompt style: {activeProfile.prompt_verbosity || "standard"} ·
              Explanation detail: {activeProfile.explanation_detail || "standard"} ·
              Terminology: {activeProfile.terminology_level || "mixed"}
            </p>
          )}
        </div>

        <div className="drawer-section">
          <h4>Rule fitness tracking</h4>
          <div className="level-grid">
            {[
              { label: "AUTO", value: null },
              { label: "ON", value: true },
              { label: "OFF", value: false },
            ].map((option) => (
              <button
                key={option.label}
                className={`mode-button ${ruleFitnessOverride === option.value ? "is-active" : ""}`}
                onClick={() => handleRuleFitnessChange(option.value)}
                disabled={!projectId || ruleFitnessSaving}
              >
                {option.label}
              </button>
            ))}
          </div>
          <p className="helper-text" style={{marginTop:"12px"}}>
            {ruleFitnessHelperText()}
          </p>
          {!projectId && (
            <p className="helper-text" style={{marginTop:"8px"}}>
              Create a project first to persist this setting.
            </p>
          )}
        </div>

        <div className="drawer-section">
          <h4>Quick links</h4>
          <div className="button-row">
            <a className="secondary-button" href="/onboarding">Open guide</a>
            <a className="secondary-button" href="/calibration">Profile recalibration</a>
          </div>
        </div>

        <div className="drawer-section">
          <h4>Agent registry</h4>
          <div className="agent-list">
            {agents.slice(0, 18).map((agent) => (
              <div key={agent.agent_id} className="agent-row">
                <strong>{agent.display_name || agent.agent_id}</strong>
                <span>{toTitleCase(agent.provider)} · {agent.model_id}</span>
                <span>{Object.keys(agent.capabilities || {}).slice(0, 4).map(toTitleCase).join(", ")}</span>
              </div>
            ))}
          </div>
        </div>

        <div className="drawer-section">
          <h4>Rule Files</h4>
          <p className="helper-text" style={{marginBottom:"12px"}}>
            Enable or disable rule modules loaded into agent prompts.
          </p>
          <div className="agent-list">
            {rules.map((rule) => (
              <div key={rule.rule_id} className="agent-row rule-row">
                <div className="rule-meta">
                  <strong>{rule.filename}</strong>
                  {rule.locked && <span className="inline-note rule-required">(required)</span>}
                </div>
                <span className="status-chip rule-tier">{getRuleTierLabel(rule.tier)}</span>
                <label className="rule-toggle" aria-label={`Toggle ${rule.filename}`}>
                  <input
                    type="checkbox"
                    checked={Boolean(rule.enabled) || rule.locked}
                    disabled={rule.locked}
                    onChange={(event) => handleRuleToggle(rule.rule_id, event.target.checked, rule.locked)}
                  />
                  <span className="slider"></span>
                </label>
              </div>
            ))}
            {rules.length === 0 && (
              <p className="empty-state">No rule files found.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function BuildWorkspace(props) {
  const { view } = props;

  if (view === "input") return <InputWorkspace {...props} />;
  if (view === "plan") return <PlanWorkspace {...props} />;
  if (view === "execute") return <ExecutionWorkspace {...props} />;
  return <CompletionWorkspace {...props} />;
}

class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="content-card">
          <h3>Render error</h3>
          <p>{this.state.error?.message || "Unexpected UI error."}</p>
        </div>
      );
    }
    return this.props.children;
  }
}

window.NOPREPP_COMPONENTS = {
  Header,
  StepRibbon,
  TaskRepository,
  Tabs,
  HeroCard,
  ReviewControls,
  RelevantProjectsPanel,
  ClarificationPanel,
  ProposalReviewPanel,
  InputWorkspace,
  PlanWorkspace,
  ExecutionWorkspace,
  CostWorkspace,
  ExplainWorkspace,
  CompletionWorkspace,
  InsightRail,
  SettingsDrawer,
  BuildWorkspace,
  ErrorBoundary,
};
