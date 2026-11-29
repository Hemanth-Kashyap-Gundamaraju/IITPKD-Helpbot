from backend.utils import link_discovery

link_discoverer = link_discovery.LinkDiscoverer("http://iitpkd.ac.in", 25)


def test_is_worth_crawling_non_iitpkd_domain():
    url = "http://google.com"
    assert link_discoverer._is_worth_crawling(url) is False
    assert link_discoverer._is_worth_crawling("http://sac.iitpkd.ac.in") is True
    assert link_discoverer._is_worth_crawling("http://iitpk.ac.in") is False
    assert link_discoverer._is_worth_crawling("http://iitpkd.com") is False
    assert link_discoverer._is_worth_crawling("http://iitpkd.in") is False
    assert link_discoverer._is_worth_crawling("http://iitpkd.ac") is False


def test_is_worth_crawling_non_webpage_domain():
    assert link_discoverer._is_worth_crawling("http://iitpkd.pdf") is False
    assert link_discoverer._is_worth_crawling("http://iitpkd.png") is False
    assert link_discoverer._is_worth_crawling("http://iitpkd.jpeg") is False
    assert link_discoverer._is_worth_crawling("http://iitpkd.jpg") is False
    assert link_discoverer._is_worth_crawling("http://iitpkd.zip") is False
    assert link_discoverer._is_worth_crawling("http://iitpkd.docs") is False
    assert link_discoverer._is_worth_crawling("http://iitpkd.ac.in/docs") is True


def test_is_worth_crawling_in_discovered_urls():
    assert link_discoverer._is_worth_crawling("http://iitpkd.ac.in") is False
    assert link_discoverer._is_worth_crawling("http://iitpkd.ac.in/about") is True
