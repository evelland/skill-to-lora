"""Stage 3.1 pilot CLI: stronger skill-derived data, no automatic training."""
from __future__ import annotations
import argparse
import json

from . import stage31_data as d, stage3_data as old
from .stage3_teacher import OpenAITeacher


def main():
    p=argparse.ArgumentParser(description='Stage 3.1: behavioral coverage + controlled counterfactuals')
    subs=p.add_subparsers(dest='command',required=True)
    def basic(name):
        q=subs.add_parser(name)
        q.add_argument('--skill',required=True)
        q.add_argument('--plan',required=True)
        q.add_argument('--dimensions',required=True)
        q.add_argument('--out',required=True)
        return q
    q=basic('dimensions')
    q.add_argument('--model',default='gpt-6.2-astra')
    q.add_argument('--effort',default='medium',choices=('low','medium','high','xhigh'))
    q=basic('propose')
    q.add_argument('--model',default='gpt-6.2-astra')
    q.add_argument('--effort',default='medium',choices=('low','medium','high','xhigh'))
    q.add_argument('--count',type=int,default=50)
    q.add_argument('--per-batch',type=int,default=4)
    q.add_argument('--assessment',help='Optional source-grounded capability preflight JSON')
    q.add_argument('--resume',action='store_true')
    q=basic('recover-rejected')
    q.add_argument('--diagnostic',required=True)
    q.add_argument('--candidate-index',type=int,default=1)
    q.add_argument('--apply',action='store_true',
                   help='Explicitly append a verified unlabelled candidate (dry run by default)')
    q=basic('verify-pairs')
    q.add_argument('--input',required=True)
    q.add_argument('--model',default='gpt-6.2-sol')
    q.add_argument('--effort',default='medium',choices=('low','medium','high','xhigh'))
    q.add_argument('--resume',action='store_true')
    q=basic('screen')
    q.add_argument('--input',required=True)
    q.add_argument('--pair-reviews')
    q=subs.add_parser('audit')
    q.add_argument('--input',required=True);q.add_argument('--dimensions',required=True)
    q.add_argument('--out')
    a=p.parse_args()
    if a.command=='dimensions':
        result=d.dimensions(a.skill,a.plan,a.out,OpenAITeacher(a.model,a.effort))
    elif a.command=='propose':
        result=d.propose(a.skill,a.plan,a.dimensions,a.out,
                         OpenAITeacher(a.model,a.effort),count=a.count,
                         per_batch=a.per_batch,resume=a.resume,
                         assessment_path=a.assessment)
    elif a.command=='recover-rejected':
        result=d.recover_rejected_natural_case(
            a.skill,a.plan,a.dimensions,a.out,a.diagnostic,
            candidate_index=a.candidate_index,apply=a.apply)
    elif a.command=='verify-pairs':
        result=d.verify_pairs(a.skill,a.plan,a.dimensions,a.input,a.out,
                              OpenAITeacher(a.model,a.effort),resume=a.resume)
    elif a.command=='screen':
        result=d.screen_checked(a.skill,a.plan,a.dimensions,a.input,a.out,
                                pair_reviews=a.pair_reviews)
    elif a.command=='audit':
        result=d.audit(a.input,a.dimensions,out=a.out)
    else:raise AssertionError('unknown command')
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))

if __name__=='__main__':main()
