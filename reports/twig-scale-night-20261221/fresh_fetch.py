from holdout_fetch import *
import inspect
additional.update(hall_day='car_urban_day_city_hall',hall_night='car_urban_night_city_hall',penno_night='car_urban_night_penno_small_loop',ritten='car_urban_day_rittenhouse')
src=inspect.getsource(get_more).replace('901','601').replace('2200*2**20','1450*2**20')
exec(src,globals())
if __name__=='__main__':
    for n in sys.argv[1:] or list(additional)[2:]:
        if (Path('frames')/n/'metadata.json').exists():continue
        try:get_more(n)
        except Exception:traceback.print_exc()
