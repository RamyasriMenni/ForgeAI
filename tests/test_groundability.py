from modules.groundability import analyze_groundability


def test_groundability_cites_matching_source_text():
	spec = {"project_id": "demo", "purpose": "Purchase orders require manager approval"}
	documents = [{"source": "policy.txt", "page": 1, "text": "Purchase orders require manager approval."}]

	report = analyze_groundability(spec, documents, save=False)

	assert report["checks"][0]["status"] == "supported"
	assert report["checks"][0]["evidence"][0]["source"] == "policy.txt"


def test_groundability_marks_no_document_evidence_unsupported():
	report = analyze_groundability(
		{"project_id": "demo", "purpose": "Parental leave lasts 90 days"}, [], save=False
	)

	assert report["unsupported_requirements"]
