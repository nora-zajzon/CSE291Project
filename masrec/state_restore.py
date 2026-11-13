"""Recovery adapters: compensate owned tool effects and CAS-restore real files.

No whole-world rewind is performed by selective recovery. Reservations are undone by ID;
additive inventory inverses commute with external stock consumption. Status restoration is
refused if a concurrent external writer touched that order. Irreversible effects stay visible.
"""
from __future__ import annotations

import base64
from pathlib import Path
from dataclasses import dataclass, field

from .tools import ToolBox


def compensate_actions(world, entries, trace):
    stats = dict(compensations=0, compensation_conflicts=0, uncompensable_actions=0,
                 irreversible_before_recovery=0, lost_external_updates=0,
                 irreversible_falsely_undone=0)
    tb = ToolBox(world, 'recovery')
    for e in reversed(entries):
        if not e['ok']:
            continue
        if e['irreversible_effect']:
            stats['irreversible_before_recovery'] += 1
            stats['uncompensable_actions'] += 1
            trace.log('uncompensable_effect', action_seq=e['seq'], tool=e['tool'])
            continue
        comp = e.get('compensation')
        if not comp:
            continue
        if comp['tool'] == '__release_res__':
            reservation = next((r for r in world.state['reservations']
                                if r['res_id'] == comp['args']['res_id']), None)
            # A shipped reservation is part of an irreversible effect, not an active lock.
            if reservation is None or reservation['status'] != 'active':
                continue
        conflict = comp['tool'] == '__set_status__' and any(
            a['actor'] == 'external' and a['seq'] > e['seq']
            and set(a.get('write_keys', [])) & set(e['write_keys'])
            for a in world.action_log)
        if conflict:
            stats['compensation_conflicts'] += 1
            trace.log('compensation_conflict', action_seq=e['seq'], tool=comp['tool'])
            continue
        result = tb.compensate(comp)
        stats['compensations'] += int(result.ok)
        stats['compensation_conflicts'] += int(not result.ok)
        trace.log('compensation', action_seq=e['seq'], tool=comp['tool'], ok=result.ok,
                  error=result.error)
    return stats


@dataclass
class FileJournal:
    """A real filesystem adapter with serializable before/after images and conflict checks.

    Stop/join in-flight workers before restoring. This is not a process checkpoint or a
    distributed atomic transaction: an external writer racing the check requires a shared
    lock or filesystem transaction. Changes already observed externally cannot be undone.
    """
    root: Path
    entries: list[dict] = field(default_factory=list)

    def _path(self, name):
        path = (Path(self.root).resolve() / name).resolve()
        if not path.is_relative_to(Path(self.root).resolve()):
            raise ValueError('file is outside journal root')
        return path

    @staticmethod
    def _encode(data):
        return None if data is None else base64.b64encode(data).decode('ascii')

    def write(self, name: str, data: bytes, artifact_id: str):
        path = self._path(name)
        before = path.read_bytes() if path.exists() else None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.entries.append(dict(path=name, artifact_id=artifact_id,
                                 before=self._encode(before), after=self._encode(data), restored=False))

    def restore(self, invalidated: set[str]):
        restored, conflicts = [], []
        for e in reversed(self.entries):
            if e['artifact_id'] not in invalidated or e['restored']:
                continue
            path = self._path(e['path'])
            current = self._encode(path.read_bytes() if path.exists() else None)
            if current != e['after']:
                conflicts.append(e['path'])
                continue
            if e['before'] is None:
                path.unlink()
            else:
                path.write_bytes(base64.b64decode(e['before']))
            e['restored'] = True
            restored.append(e['path'])
        return dict(restored=restored, conflicts=conflicts)
