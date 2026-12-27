import os
from pathlib import Path
def install(mode):
    from tools.native_joint import online_runtime
    assert Path(online_runtime.__file__).resolve().parents[2]==Path(__file__).parent.resolve()
    start=online_runtime.Session.start
    def begin(session,stamps,loader,pool):
        consumer=session.callback.consumer
        stream=consumer.stream
        assert session.right and not session.pace
        assert (stream.window is not None)==(mode!='singleturn-check')
        if stream.window is not None:
            assert (stream.window.gravity.observer is not None)==(mode=='singleobserver')
        assert consumer.anchor.scale is not None
        update=consumer.anchor.update
        log=(Path(os.environ['ONLINE_TMP'])/'anchor.txt').open('w',buffering=1)
        def record(original,corrected):
            update(original,corrected)
            log.write(' '.join(str(x) for x in corrected)+'\n')
        consumer.anchor.update=record
        print('INSTALLED',mode,flush=True)
        return start(session,stamps,loader,pool)
    online_runtime.Session.start=begin
