from __future__ import annotations
import json
from typing import TypedDict
from langgraph.graph import StateGraph,START,END
from workflows import Workflow,step
from workflows.events import StartEvent,StopEvent
from api_pipeline.store import digest
from thinking_quality.dependencies import dependency_report
from thinking_quality.verify import initial_known_ids
from thinking_quality.causal import audit_input,verify_causal
from .models import GATES,receipt
from .criteria import episode_eligible,feedback_from_receipt
from .audits import validate_context,validate_review_import,validate_call
from .teacher import teacher_dispatch
from .repair import route_feedback

class RoutingState(TypedDict):feedback:dict;history:list;budgets:dict;route:dict

def repair_graph():
    g=StateGraph(RoutingState)
    g.add_node('diagnose',lambda s:{'route':route_feedback(s['feedback'],s['history'],s['budgets'])})
    g.add_edge(START,'diagnose');g.add_edge('diagnose',END);return g.compile()

class Controller:
    def __init__(self,ledger,criteria=None):
        self.ledger=ledger;self.criteria=criteria or {'criteria_version':'v4.1-teacher-first'};self.router=repair_graph()


class FeedbackWorkflow(Workflow):
    def __init__(self,controller,teachers,services,**kwargs):super().__init__(**kwargs);self.controller=controller;self.teachers=teachers;self.services=services
    @step
    async def evaluate(self,ev:StartEvent)->StopEvent:
        return StopEvent(result=self.controller.evaluate(self.teachers[ev.attempt_id],self.services))
