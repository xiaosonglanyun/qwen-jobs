PREFIX ?= $(HOME)/.local/lib/qwen-jobs
PYTHON ?= python3
.PHONY: test install

test:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s tests -v
	sh -n qwen-hip
	bash -n serve-hip.sh

install:
	@test -n "$(PREFIX)" && test "$(PREFIX)" != /
	install -d "$(DESTDIR)$(PREFIX)/bundle" "$(DESTDIR)$(PREFIX)/examples"
	install -m 755 qwen-hip serve-hip.sh "$(DESTDIR)$(PREFIX)/"
	install -m 644 bundle/*.py "$(DESTDIR)$(PREFIX)/bundle/"
	install -m 644 examples/sample.txt "$(DESTDIR)$(PREFIX)/examples/"
	install -m 644 examples/manuscript_review.py "$(DESTDIR)$(PREFIX)/examples/"
	install -m 644 README.md "$(DESTDIR)$(PREFIX)/"

SNAPSHOT = snapshot/example-deployment
RESTORE_TO ?=
.PHONY: verify-snapshot restore-snapshot
verify-snapshot:
	cd "$(SNAPSHOT)" && sha256sum --quiet -c SHA256SUMS
restore-snapshot:
	tools/restore-snapshot.sh "$(SNAPSHOT)" "$(RESTORE_TO)"

.PHONY: replay
replay: verify-snapshot
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/replay_queue.py

.PHONY: capture-runtime-lock
capture-runtime-lock:
	$(PYTHON) tools/capture-runtime-lock.py
