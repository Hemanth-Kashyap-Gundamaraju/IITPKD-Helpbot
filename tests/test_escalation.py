from backend.utils.escalation import EscalationHandler


def test_escalation_handler():
    handler = EscalationHandler()

    # Fee payment issues
    response = handler.check_escalation("my fee is not reflecting in the portal")
    assert response is not None
    assert "accounts@iitpkd.ac.in" in response

    # Hostel room issues (including common spelling variants)
    response = handler.check_escalation("i want to change my hostel room")
    assert response is not None
    assert "hostelmanager@iitpkd.ac.in" in response

    typo_room = handler.check_escalation("my room is not alloted")
    assert typo_room is not None
    assert "hostelmanager@iitpkd.ac.in" in typo_room

    # Email login issues
    response = handler.check_escalation("smail login not working")
    assert response is not None
    assert "sysadmin@iitpkd.ac.in" in response

    # Anti-ragging emergency
    response = handler.check_escalation("someone is ragging me in hostel")
    assert response is not None
    assert "antiragging" in response
    assert handler.check_escalation("seniors ragged me") is not None

    # Medical emergency escalates; informational medical facility query does not
    assert handler.check_escalation("I need a doctor, medical emergency") is not None
    assert handler.check_escalation("what medical facilities exist on campus?") is None

    # Regular query should not escalate
    response = handler.check_escalation("who is the director of iitpkd?")
    assert response is None
