"""One way to put a saved object on disk and get it back."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Self

from muutils.json_serialize import SerializableDataclass
from zanj import ZANJ


class Record(SerializableDataclass):
    """Base for everything a stage saves.

    A ``.zanj`` path stores arrays and tensors natively; any other suffix is
    plain JSON, for small records worth reading by eye. Subclasses are declared
    with ``@serializable_dataclass``, which supplies ``serialize`` and ``load``.
    """

    def save(self, path: str | Path) -> None:
        """Write this record, creating its parent directory."""
        destination: Path = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix == ".zanj":
            # Hex metadata keeps the shape of empty arrays, which the default drops.
            ZANJ(internal_array_mode="array_hex_meta").save(self, destination)
        else:
            # ``serialize`` leaves records nested in lists as objects; finish the job.
            destination.write_text(
                json.dumps(
                    self.serialize(),
                    indent=2,
                    default=lambda record: record.serialize(),
                )
            )

    @classmethod
    def read(cls, path: str | Path) -> Self:
        """Read a record written by ``save``."""
        source: Path = Path(path)
        if source.suffix == ".zanj":
            record: Self = ZANJ().read(source)
            assert isinstance(record, cls), f"{source} holds a {type(record).__name__}"
            return record
        return cls.load(json.loads(source.read_text()))
