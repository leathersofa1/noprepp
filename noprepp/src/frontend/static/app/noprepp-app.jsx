const { useEffect, useMemo, useState } = React;
const {
  REVIEW_LANES,
  parseBudgetValue,
  formatCurrency,
  deriveProjectName,
  api,
  ensureUser,
  createProjectForRequest,
} = window.NOPREPP_RUNTIME;
const {
  Header,
  StepRibbon,
  TaskRepository,
  Tabs,
  CostWorkspace,
  ExplainWorkspace,
  InsightRail,
  SettingsDrawer,
  BuildWorkspace,
  ErrorBoundary,
} = window.NOPREPP_COMPONENTS;

function App() {
  const [versionLabel, setVersionLabel] = useState("Version loading");
  const [view, setView] = useState("input");
  const [activeTab, setActiveTab] = useState("build");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [skillLevel, setSkillLevel] = useState(localStorage.getItem("noprepp_skill_level") || "beginner");
  const [dialMode, setDialMode] = useState("balanced");
  const [budgetCap, setBudgetCap] = useState(localStorage.getItem("noprepp_budget_cap") || "");
  const [userId, setUserId] = useState(localStorage.getItem("noprepp_user_id") || "");
  const [projectId, setProjectId] = useState(localStorage.getItem("noprepp_project_id") || "");
  const [projectName, setProjectName] = useState(localStorage.getItem("noprepp_project_name") || "");
  const [userRequest, setUserRequest] = useState("");
  const [proposals, setProposals] = useState([]);
  const [recommendedProposalId, setRecommendedProposalId] = useState("");
  const [selectedProposalId, setSelectedProposalId] = useState("");
  const [clarification, setClarification] = useState("");
  const [plan, setPlan] = useState(null);
  const [preview, setPreview] = useState(null);
  const [budgetEstimate, setBudgetEstimate] = useState(null);
  const [scanResults, setScanResults] = useState(null);
  const [showRelevantProjects, setShowRelevantProjects] = useState(false);
  const [scanLoading, setScanLoading] = useState(false);
  const [scanError, setScanError] = useState("");
  const [planningLoading, setPlanningLoading] = useState(false);
  const [planningError, setPlanningError] = useState("");
  const [selectedTaskIndex, setSelectedTaskIndex] = useState(0);
  const [executionResults, setExecutionResults] = useState([]);
  const [executionSummary, setExecutionSummary] = useState(null);
  const [inputError, setInputError] = useState("");
  const [inputLoading, setInputLoading] = useState(false);

  const selectedProposal = useMemo(
    () => proposals.find((proposal) => proposal.proposal_id === selectedProposalId) || null,
    [proposals, selectedProposalId]
  );

  useEffect(() => {
    api.get("/api/health")
      .then((data) => setVersionLabel(`Version ${data.version || "unknown"}`))
      .catch(() => setVersionLabel("Version unavailable"));
  }, []);

  useEffect(() => {
    setPlan(selectedProposal?.plan || null);
    setPreview(selectedProposal?.preview || null);
    setBudgetEstimate(selectedProposal?.cost_estimate || null);
  }, [selectedProposal]);

  const budgetLabel = useMemo(() => {
    if (executionSummary?.total_cost_usd) {
      return `Spent ${formatCurrency(executionSummary.total_cost_usd)}`;
    }
    if (preview) {
      return `${formatCurrency(preview.total_cost_low)} - ${formatCurrency(preview.total_cost_high)}`;
    }
    if (parseBudgetValue(budgetCap)) {
      return `Cap ${formatCurrency(parseBudgetValue(budgetCap))}`;
    }
    return "Budget pending";
  }, [preview, executionSummary, budgetCap]);

  const hasPlan = Boolean(selectedProposal || plan || preview);

  async function generateProposals({
    requestText = userRequest,
    nextProjectId = projectId,
    nextUserId = userId,
    nextDialMode = dialMode,
    nextBudgetCap = budgetCap,
  } = {}) {
    if (!nextProjectId || !nextUserId || !requestText.trim()) return;
    setPlanningLoading(true);
    setPlanningError("");
    setClarification("");
    setShowRelevantProjects(false);
    setScanResults(null);
    setScanError("");
    try {
      const planning = await api.post("/api/auto/plans", {
        user_message: requestText.trim(),
        project_id: nextProjectId,
        user_id: nextUserId,
        budget_cap: parseBudgetValue(nextBudgetCap),
        planning_preferences: {
          mode: nextDialMode,
          budget_cap: parseBudgetValue(nextBudgetCap),
        },
        modes: REVIEW_LANES.map((lane) => lane.id),
      });
      const nextProposals = planning.proposals || [];
      const recommended = planning.recommended_proposal_id
        || nextProposals.find((proposal) => proposal.status === "ready")?.proposal_id
        || nextProposals[0]?.proposal_id
        || "";
      setProposals(nextProposals);
      setRecommendedProposalId(planning.recommended_proposal_id || "");
      setSelectedProposalId(recommended);
      if (planning.status === "clarification_needed") {
        const clarificationText = nextProposals.find((proposal) => proposal.status === "clarification_needed")?.clarification
          || "The engine needs more detail before any proposal can be approved.";
        setClarification(clarificationText);
      }
      try {
        await api.put(`/api/projects/${nextProjectId}/dial`, { mode: nextDialMode, lock_weights: false });
      } catch (err) {}
    } catch (err) {
      setPlanningError(err.message || "Could not generate proposal options.");
    } finally {
      setPlanningLoading(false);
    }
  }

  async function loadRelevantProjects() {
    if (!userRequest.trim()) return;

    const scanPayload = {
      project_description: userRequest.trim(),
      project_name: deriveProjectName(userRequest),
      task_types: (selectedProposal?.plan?.tasks || []).map((task) => task.task_type),
    };

    setShowRelevantProjects(true);
    setScanLoading(true);
    setScanError("");

    try {
      let scanData = null;

      try {
        scanData = await api.post("/api/scan", scanPayload);
      } catch (err) {
        scanData = null;
      }

      const hasMeaningfulResults = Boolean(
        (scanData?.results || []).length ||
        (scanData?.libraries_found || []).length ||
        (scanData?.patterns_found || []).length
      );

      if (!hasMeaningfulResults) {
        scanData = await api.post("/api/scan/offline", scanPayload);
      }

      setScanResults(scanData);
    } catch (err) {
      setScanError(err.message || "Could not load relevant projects.");
    } finally {
      setScanLoading(false);
    }
  }

  async function startPlanning() {
    if (!userRequest.trim()) return;
    setInputLoading(true);
    setInputError("");
    try {
      const parsedBudgetCap = parseBudgetValue(budgetCap);
      const ensuredUserId = await ensureUser(userId, skillLevel);
      setUserId(ensuredUserId);
      localStorage.setItem("noprepp_user_id", ensuredUserId);

      localStorage.setItem("noprepp_budget_cap", budgetCap);

      const project = await createProjectForRequest(ensuredUserId, userRequest, dialMode, parsedBudgetCap);
      setProjectId(project.project_id);
      setProjectName(project.name);
      localStorage.setItem("noprepp_project_id", project.project_id);
      localStorage.setItem("noprepp_project_name", project.name);
      setProposals([]);
      setRecommendedProposalId("");
      setSelectedProposalId("");
      setClarification("");
      setView("plan");
      setActiveTab("build");
      await generateProposals({
        requestText: userRequest,
        nextProjectId: project.project_id,
        nextUserId: ensuredUserId,
        nextDialMode: dialMode,
        nextBudgetCap: budgetCap,
      });
    } catch (err) {
      setInputError(err.message || "Could not start planning.");
    } finally {
      setInputLoading(false);
    }
  }

  async function handlePlanApproved(proposal, nextScanResults) {
    if (!proposal || proposal.status !== "ready") return;
    setPlanningError("");
    try {
      await api.post("/api/plan/approve", {
        request: {
          plan: proposal.plan,
          project_id: projectId,
          weight_mode: proposal.mode || dialMode,
          budget_cap: parseBudgetValue(budgetCap),
        },
        approval: {
          approval: "approved",
        },
      });
      setSelectedProposalId(proposal.proposal_id);
      setScanResults(nextScanResults || scanResults);
      setView("execute");
      setActiveTab("build");
    } catch (err) {
      setPlanningError(err.message || "Could not approve the selected proposal.");
    }
  }

  function handleExecutionComplete(results, summary) {
    setExecutionResults(results || []);
    if (summary) setExecutionSummary(summary);
    setView("complete");
    setActiveTab("build");
  }

  function handleNewBuild() {
    setView("input");
    setActiveTab("build");
    setProjectId("");
    setProjectName("");
    setProposals([]);
    setRecommendedProposalId("");
    setSelectedProposalId("");
    setClarification("");
    setPlan(null);
    setPreview(null);
    setBudgetEstimate(null);
    setScanResults(null);
    setShowRelevantProjects(false);
    setScanError("");
    setPlanningError("");
    setSelectedTaskIndex(0);
    setExecutionResults([]);
    setExecutionSummary(null);
    localStorage.removeItem("noprepp_project_id");
    localStorage.removeItem("noprepp_project_name");
  }

  return (
    <div className="studio-shell">
      <div className="studio-frame">
        <Header
          projectName={projectName}
          skillLevel={skillLevel}
          budgetLabel={budgetLabel}
          versionLabel={versionLabel}
          onOpenSettings={() => setSettingsOpen(true)}
        />

        <StepRibbon view={view} />

        <div className="workspace-grid">
          <TaskRepository
            projectName={projectName}
            executionResults={executionResults}
            selectedTaskIndex={selectedTaskIndex}
            onNew={handleNewBuild}
          />

          <main className="surface-panel center-workspace">
            <div className="workspace-top">
              <div className="workspace-title">
                <h2>{activeTab === "build" ? "Build workspace" : activeTab === "cost" ? "Cost workspace" : "Explain workspace"}</h2>
                <p>
                  {activeTab === "build" && "The main canvas follows the current step. Review is the default center of gravity, not an afterthought."}
                  {activeTab === "cost" && "Cost stays visible as the work evolves, so users can trust the orchestration instead of guessing what it cost."}
                  {activeTab === "explain" && "This surface shows why a task was routed the way it was and what alternatives were considered."}
                </p>
              </div>
              <Tabs visible={hasPlan} activeTab={activeTab} onChange={setActiveTab} />
            </div>

            <ErrorBoundary>
              {activeTab === "build" && (
                <BuildWorkspace
                  view={view}
                  value={userRequest}
                  onChange={setUserRequest}
                  onSubmit={startPlanning}
                  loading={inputLoading}
                  error={inputError}
                  dialMode={dialMode}
                  userRequest={userRequest}
                  budgetCap={budgetCap}
                  setDialMode={setDialMode}
                  setBudgetCap={setBudgetCap}
                  proposals={proposals}
                  recommendedProposalId={recommendedProposalId}
                  selectedProposalId={selectedProposalId}
                  onSelectProposal={setSelectedProposalId}
                  clarification={clarification}
                  planningLoading={planningLoading}
                  planningError={planningError}
                  onGenerateProposals={() => generateProposals()}
                  onCheckRelevantProjects={loadRelevantProjects}
                  checkingRelevantProjects={scanLoading}
                  scanResults={scanResults}
                  scanError={scanError}
                  showRelevantProjects={showRelevantProjects}
                  onChangeUserRequest={setUserRequest}
                  onPlanApproved={handlePlanApproved}
                  selectedTaskIndex={selectedTaskIndex}
                  setSelectedTaskIndex={setSelectedTaskIndex}
                  plan={plan}
                  preview={preview}
                  executionResults={executionResults}
                  executionSummary={executionSummary}
                  onComplete={handleExecutionComplete}
                  projectName={projectName}
                  onNew={handleNewBuild}
                  projectId={projectId}
                  userId={userId}
                />
              )}

              {activeTab === "cost" && (
                <CostWorkspace
                  preview={preview}
                  budgetEstimate={budgetEstimate}
                  executionSummary={executionSummary}
                  executionResults={executionResults}
                />
              )}

              {activeTab === "explain" && (
                <ExplainWorkspace
                  plan={plan}
                  preview={preview}
                  dialMode={dialMode}
                  selectedTaskIndex={selectedTaskIndex}
                />
              )}
            </ErrorBoundary>
          </main>

          <InsightRail
            view={view}
            preview={preview}
            plan={plan}
            selectedTaskIndex={selectedTaskIndex}
            executionResults={executionResults}
            executionSummary={executionSummary}
          />
        </div>
      </div>

      <SettingsDrawer
        open={settingsOpen}
        skillLevel={skillLevel}
        setSkillLevel={setSkillLevel}
        userId={userId}
        projectId={projectId}
        onClose={() => setSettingsOpen(false)}
      />
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
