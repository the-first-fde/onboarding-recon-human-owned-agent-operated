"""합성 Streamlit AppTest의 공용 UI 동작 도우미."""


APP_TEST_TIMEOUT = 60


def select_row(app, row=0):
    # AppTest에는 dataframe 선택 API가 없어 실제 위젯의 선택 이벤트 상태를 주입한다.
    key = app.dataframe[0].key
    app.session_state[key] = {'selection': {'rows': [row], 'columns': [], 'cells': []}}
    return app.run(timeout=APP_TEST_TIMEOUT)

