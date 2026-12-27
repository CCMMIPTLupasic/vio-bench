from fresh_fetch import *
additional.update(spot_easy='spot_forest_easy_1',spot_hard='spot_forest_hard')
if __name__=='__main__':
    for n in ('spot_easy','spot_hard'):
        if (Path('frames')/n/'metadata.json').exists():continue
        try:get_more(n)
        except Exception:traceback.print_exc()
