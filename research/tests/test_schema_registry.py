from research.common.schema import Prediction, clean_codes
import research.systems as systems


def test_clean_codes():
    assert clean_codes(["0101210000", "0101 21 000 0", "123", None, "0101210000", 8471300000]) == [
        "0101210000", "8471300000"]
    assert clean_codes(None) == []


def test_prediction_roundtrip_and_returned():
    p = Prediction("x", "s", ["1111111111", "2222222222"], selected_codes=["2222222222"])
    q = Prediction.from_json(p.to_json())
    assert q == p and q.returned == ["2222222222"]
    assert Prediction("x", "s", ["1111111111"]).returned == ["1111111111"]


def test_registry_register_and_get():
    @systems.register("_test_echo")
    class Echo:
        def __init__(self, k=1):
            self.k = k

        def config(self):
            return {"k": self.k}

    s = systems.get_system("_test_echo", k=5)
    assert s.config() == {"k": 5} and Echo.name == "_test_echo"
    try:
        systems.get_system("_no_such_system")
    except KeyError as e:
        assert "unknown system" in str(e)
    else:
        raise AssertionError("KeyError expected")
    systems.REGISTRY.pop("_test_echo")


def test_registry_duplicate_name_rejected():
    @systems.register("_test_dup")
    class A:
        pass

    try:
        @systems.register("_test_dup")
        class B:
            pass
    except ValueError:
        pass
    else:
        raise AssertionError("ValueError expected")
    finally:
        systems.REGISTRY.pop("_test_dup", None)


def test_discover_tolerates_broken_module(tmp_path, monkeypatch, caplog):
    pkg = tmp_path / "research_systems_fake"
    pkg.mkdir()
    (pkg / "good.py").write_text("X = 1\n")
    (pkg / "bad.py").write_text("raise RuntimeError('half written')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(systems, "__path__", [str(pkg)])
    monkeypatch.setattr(systems, "__name__", "research_systems_fake")
    monkeypatch.setattr(systems, "_discovered", False)
    monkeypatch.setattr(systems, "FAILED", {})
    (pkg / "__init__.py").write_text("")
    systems.discover(force=True)
    assert "research_systems_fake.bad" in systems.FAILED
    assert "research_systems_fake.good" not in systems.FAILED
