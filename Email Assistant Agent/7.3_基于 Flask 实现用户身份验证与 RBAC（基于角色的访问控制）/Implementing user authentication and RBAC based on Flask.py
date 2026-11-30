# 基于 Flask-Login 与 Werkzeug 实现的安全 RBAC 系统
# 测试普通用户：
#     账号：user，密码：user123
#     登录后显示角色为 user，无法看到“管理员后台”按钮；如果手动在地址栏输入 [http://127.0.0.1:5000/admin/settings](http://127.0.0.1:5000/admin/settings)，会被 @role_required 拦截并提示“权限不足”。
# 测试管理员：
#     账号：admin，密码：admin123
#     登录后拥有全部权限，可以正常访问 /admin/settings 后台页面。
from functools import wraps
from flask import Flask, render_template_string, redirect, url_for, request, flash
from flask_login import (
    LoginManager, UserMixin, login_user, logout_user,
    login_required, current_user
)
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = 'super-secret-key-change-in-production'  # 生产环境请使用随机强密钥

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = "请先登录以访问该页面。"
login_manager.login_message_category = "danger"

# ================= 1. 模拟用户数据库（采用安全的密码哈希） =================
USERS_DB = {
    'admin': {
        'password_hash': generate_password_hash('admin123'),
        'role': 'admin'
    },
    'user': {
        'password_hash': generate_password_hash('user123'),
        'role': 'user'
    }
}

class User(UserMixin):
    def __init__(self, username, role):
        self.id = username
        self.role = role

    def has_role(self, role_name: str) -> bool:
        """检查用户是否具备指定角色"""
        return self.role == role_name

@login_manager.user_loader
def load_user(username):
    user_data = USERS_DB.get(username)
    if not user_data:
        return None
    return User(username=username, role=user_data['role'])

# ================= 2. 权限控制装饰器 (RBAC Core) =================
def role_required(*roles):
    """
    基于角色的访问控制装饰器
    用法: @role_required('admin') 或 @role_required('admin', 'manager')
    """
    def decorator(f):
        @wraps(f)
        @login_required
        def decorated_function(*args, **kwargs):
            if current_user.role not in roles:
                flash("权限不足：您无权访问该资源！", "danger")
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator

# ================= 3. 路由逻辑 =================
@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        user_data = USERS_DB.get(username)
        # 使用安全的哈希对比验证密码
        if user_data and check_password_hash(user_data['password_hash'], password):
            user_obj = User(username, user_data['role'])
            login_user(user_obj)
            flash("登录成功！", "success")
            next_page = request.args.get('next')
            return redirect(next_page or url_for('dashboard'))
        else:
            flash("用户名或密码错误！", "danger")

    return render_template_string(LOGIN_TEMPLATE)

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template_string(DASHBOARD_TEMPLATE)

@app.route('/admin/settings')
@role_required('admin')  # 仅限管理员角色访问
def admin_settings():
    return render_template_string(ADMIN_TEMPLATE)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash("您已成功退出登录。", "info")
    return redirect(url_for('login'))

# ================= 4. 内嵌 HTML 模板（可以直接运行） =================
BASE_HTML = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>Flask RBAC 演示</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body class="bg-light">
<div class="container mt-5" style="max-width: 600px;">
    {% with messages = get_flashed_messages(with_categories=true) %}
      {% if messages %}
        {% for category, message in messages %}
          <div class="alert alert-{{ category }} alert-dismissible fade show" role="alert">
            {{ message }}
          </div>
        {% endfor %}
      {% endif %}
    {% endwith %}
    {% block content %}{% endblock %}
</div>
</body>
</html>
"""

LOGIN_TEMPLATE = BASE_HTML.replace('{% block content %}{% endblock %}', """
<div class="card shadow">
    <div class="card-header bg-primary text-white"><h4>用户登录</h4></div>
    <div class="card-body">
        <form method="POST">
            <div class="mb-3">
                <label class="form-label">用户名</label>
                <input type="text" name="username" class="form-control" required placeholder="admin 或 user">
            </div>
            <div class="mb-3">
                <label class="form-label">密码</label>
                <input type="password" name="password" class="form-control" required placeholder="admin123 或 user123">
            </div>
            <button type="submit" class="btn btn-primary w-100">登录</button>
        </form>
    </div>
</div>
""")

DASHBOARD_TEMPLATE = BASE_HTML.replace('{% block content %}{% endblock %}', """
<div class="card shadow">
    <div class="card-body">
        <h3>欢迎, {{ current_user.id }}!</h3>
        <p>您的角色权限为：<span class="badge bg-info">{{ current_user.role }}</span></p>
        <hr>
        <div class="d-flex gap-2">
            {% if current_user.has_role('admin') %}
                <a href="{{ url_for('admin_settings') }}" class="btn btn-warning">进入管理员后台</a>
            {% endif %}
            <a href="{{ url_for('logout') }}" class="btn btn-danger">退出登录</a>
        </div>
    </div>
</div>
""")

ADMIN_TEMPLATE = BASE_HTML.replace('{% block content %}{% endblock %}', """
<div class="card shadow border-warning">
    <div class="card-header bg-warning text-dark"><h4>⚙️ 管理员控制面板</h4></div>
    <div class="card-body">
        <p>此页面受 <code>@role_required('admin')</code> 权限保护，只有管理员可见。</p>
        <a href="{{ url_for('dashboard') }}" class="btn btn-secondary">返回 Dashboard</a>
    </div>
</div>
""")

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)  # 👈 禁用 reloader，防止 PyCharm 重新拉起进程时路径截断
