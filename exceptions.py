class RuleExistedException(Exception):
    def __init__(self, error_info):
        super(RuleExistedException, self).__init__(error_info)
        self.error_info = error_info

    def __str__(self):
        return self.error_info


class KeyNotEnoughException(Exception):
    def __init__(self, error_info):
        super(KeyNotEnoughException, self).__init__(error_info)
        self.error_info = error_info

    def __str__(self):
        return self.error_info


class HandNotCompleteException(Exception):
    def __init__(self, error_info):
        super(HandNotCompleteException, self).__init__(error_info)
        self.error_info = error_info

    def __str__(self):
        return self.error_info


class RuleInvalidException(Exception):
    def __init__(self, error_info):
        super(RuleInvalidException, self).__init__(error_info)
        self.error_info = error_info

    def __str__(self):
        return self.error_info
