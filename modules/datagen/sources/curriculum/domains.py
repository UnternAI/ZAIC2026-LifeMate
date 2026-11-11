from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.recipes import UniqueSafeLoader
import yaml


class DomainCard(Contract):
    id: Nonempty
    domain: Nonempty
    group: Nonempty
    purpose: Nonempty
    capabilities: tuple[Nonempty, ...]


class DomainCards(Contract):
    reviewed_by: str | None
    cards: tuple[DomainCard, ...]

    def check(self, *, deny, train_names=frozenset()):
        ids = [card.id for card in self.cards]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("domain card IDs must be nonempty and unique")
        if any(card.id in train_names or deny.hit(card.id) for card in self.cards):
            raise ValueError(
                "domain card ID collides with the frozen name exclusion policy"
            )
        return self


def parse_domains(raw: bytes, *, deny, train_names=frozenset()):
    value = yaml.load(raw, Loader=UniqueSafeLoader)
    return DomainCards.model_validate(value).check(deny=deny, train_names=train_names)
