from decimal import Decimal
from pydantic import Field
from pydantic import model_validator
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import Contract


class BudgetCarry(Contract):
    cap_usd: Decimal = Field(gt=0)
    settled_usd: Decimal = Field(ge=0)
    retained_usd: Decimal = Field(ge=0)
    prior_receipts: tuple[ArtifactRef, ...]

    @model_validator(mode="after")
    def bounded(self):
        if not all(
            value.is_finite()
            for value in (self.cap_usd, self.settled_usd, self.retained_usd)
        ):
            raise ValueError("finite cumulative budget required")
        if (self.settled_usd or self.retained_usd) and not self.prior_receipts:
            raise ValueError("prior charges require pinned receipt references")
        if self.settled_usd + self.retained_usd >= self.cap_usd:
            raise ValueError("no remaining cumulative budget")
        return self

    @property
    def remaining_usd(self):
        return self.cap_usd - self.settled_usd - self.retained_usd

    def constrain(self, plan, ledger):

        for ref in self.prior_receipts:
            ledger.read_artifact(ref)
        if plan.cost_ceiling_usd > self.remaining_usd:
            raise ValueError("new plan exceeds the remaining cumulative pool")
        return plan
