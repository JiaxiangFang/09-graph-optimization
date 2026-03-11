/*
 * @Description: g2o edge for LIO IMU pre-integration measurement
 * @Author: Ge Yao
 * @Date: 2020-11-29 15:47:49
 */
#ifndef LIDAR_LOCALIZATION_MODELS_GRAPH_OPTIMIZER_G2O_EDGE_EDGE_PRVAG_IMU_PRE_INTEGRATION_HPP_
#define LIDAR_LOCALIZATION_MODELS_GRAPH_OPTIMIZER_G2O_EDGE_EDGE_PRVAG_IMU_PRE_INTEGRATION_HPP_

#include <iostream>

#include <Eigen/Core>
#include <Eigen/Dense>

#include <sophus/so3.hpp>

#include <g2o/types/slam3d/types_slam3d.h>
#include <g2o/types/slam3d_addons/types_slam3d_addons.h>

#include "lidar_localization/models/graph_optimizer/g2o/vertex/vertex_prvag.hpp"

#include <g2o/core/base_binary_edge.h>

#include "glog/logging.h"

typedef Eigen::Matrix<double, 15, 1> Vector15d;

namespace g2o {

class EdgePRVAGIMUPreIntegration : public g2o::BaseBinaryEdge<15, Vector15d, g2o::VertexPRVAG, g2o::VertexPRVAG> {
public:
	EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    static const int INDEX_P = 0;
    static const int INDEX_R = 3;
    static const int INDEX_V = 6;
    static const int INDEX_A = 9;
    static const int INDEX_G = 12;

	EdgePRVAGIMUPreIntegration()
	 : g2o::BaseBinaryEdge<15, Vector15d, g2o::VertexPRVAG, g2o::VertexPRVAG>() {
	 }

	virtual void computeError() override {
        g2o::VertexPRVAG* v0 = dynamic_cast<g2o::VertexPRVAG*>(_vertices[0]);
        g2o::VertexPRVAG* v1 = dynamic_cast<g2o::VertexPRVAG*>(_vertices[1]);

		const Eigen::Vector3d &pos_i = v0->estimate().pos;
		const Sophus::SO3d    &ori_i = v0->estimate().ori;
		const Eigen::Vector3d &vel_i = v0->estimate().vel;
		const Eigen::Vector3d &b_a_i = v0->estimate().b_a;
		const Eigen::Vector3d &b_g_i = v0->estimate().b_g;

		const Eigen::Vector3d &pos_j = v1->estimate().pos;
		const Sophus::SO3d    &ori_j = v1->estimate().ori;
		const Eigen::Vector3d &vel_j = v1->estimate().vel;
		const Eigen::Vector3d &b_a_j = v1->estimate().b_a;
		const Eigen::Vector3d &b_g_j = v1->estimate().b_g;

		//
		// TODO: update pre-integration measurement caused by bias change:
		// 
		Eigen::Vector3d b_a_ii = _measurement.block<3, 1>(INDEX_A, 0);
		Eigen::Vector3d b_g_ii = _measurement.block<3, 1>(INDEX_G, 0);
		// 优化后的值 - 原值
		// updateMeasurement(b_a_i - b_a_ii, b_g_i - b_g_ii);

		Eigen::Vector3d d_b_a_i = b_a_i - b_a_ii;
        Eigen::Vector3d d_b_g_i = b_g_i - b_g_ii;

        // 构造局部的修正观测量 (使用局部变量，绝对不修改 _measurement)
        Eigen::Vector3d corrected_P = _measurement.block<3, 1>(INDEX_P, 0) + 
                                      J_.block<3, 3>(INDEX_P, INDEX_A) * d_b_a_i + 
                                      J_.block<3, 3>(INDEX_P, INDEX_G) * d_b_g_i;
        
        Sophus::SO3d corrected_R = Sophus::SO3d::exp(_measurement.block<3, 1>(INDEX_R, 0)) * 
									Sophus::SO3d::exp(J_.block<3, 3>(INDEX_R, INDEX_G) * d_b_g_i);
        
        Eigen::Vector3d corrected_V = _measurement.block<3, 1>(INDEX_V, 0) + 
                                      J_.block<3, 3>(INDEX_V, INDEX_A) * d_b_a_i + 
                                      J_.block<3, 3>(INDEX_V, INDEX_G) * d_b_g_i;

		//
		// TODO: compute error:
		//
		_error.block<3, 1>(INDEX_P, 0) = Eigen::Vector3d::Zero();
		_error.block<3, 1>(INDEX_R, 0) = Eigen::Vector3d::Zero();
		_error.block<3, 1>(INDEX_V, 0) = Eigen::Vector3d::Zero();
		_error.block<3, 1>(INDEX_A, 0) = Eigen::Vector3d::Zero();
		_error.block<3, 1>(INDEX_G, 0) = Eigen::Vector3d::Zero();

		_error.block<3, 1>(INDEX_P, 0) = ori_i.inverse() * (pos_j - pos_i - vel_i * T_ + 
											0.5 * g_ * T_ * T_) - corrected_P;
		/*Eigen::Quaterniond q = (corrected_R.inverse() * ori_i.inverse() * ori_j).unit_quaternion();
		if (q.w() < 0) {
			q.coeffs() = -q.coeffs(); // 同时反转 x, y, z, w
		}
		_error.block<3, 1>(INDEX_R, 0) = 2.0 * q.vec();*/
		_error.block<3, 1>(INDEX_R, 0) = (corrected_R.inverse() * ori_i.inverse() * ori_j).log();
		_error.block<3, 1>(INDEX_V, 0) = ori_i.inverse() * (vel_j - vel_i + g_ * T_) - 
											corrected_V;
		_error.block<3, 1>(INDEX_A, 0) = b_a_j - b_a_i;
		_error.block<3, 1>(INDEX_G, 0) = b_g_j - b_g_i;
    }

	Eigen::Matrix3d skew(const Eigen::Vector3d &v)
	{
		Eigen::Matrix3d m;
		m << 0, -v(2), v(1),
			v(2), 0, -v(0),
			-v(1), v(0), 0;
		return m;
	}

	// 新增：雅可比解析求导
	virtual void linearizeOplus() override
	{
		g2o::VertexPRVAG* v0 = dynamic_cast<g2o::VertexPRVAG*>(_vertices[0]);
		g2o::VertexPRVAG* v1 = dynamic_cast<g2o::VertexPRVAG*>(_vertices[1]);
		
		const Eigen::Vector3d &pos_i = v0->estimate().pos;
		const Sophus::SO3d &ori_i = v0->estimate().ori;
		const Eigen::Vector3d &vel_i = v0->estimate().vel;
		const Eigen::Vector3d &b_a_i = v0->estimate().b_a;
		const Eigen::Vector3d &b_g_i = v0->estimate().b_g;
		
		const Eigen::Vector3d &pos_j = v1->estimate().pos;
		const Sophus::SO3d &ori_j = v1->estimate().ori;
		const Eigen::Vector3d &vel_j = v1->estimate().vel;
		const Eigen::Vector3d &b_a_j = v1->estimate().b_a;
		const Eigen::Vector3d &b_g_j = v1->estimate().b_g;
		
		_jacobianOplusXi.setZero();
		_jacobianOplusXj.setZero();

		const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
		const Eigen::Matrix3d R_wbi_inv = ori_i.inverse().matrix();
		// 1.位置残差雅可比
		// 1.1 对i时刻 位置、姿态、速度、加速度计/陀螺仪bias
		_jacobianOplusXi.block<3, 3>(INDEX_P, INDEX_P) = - R_wbi_inv;
		_jacobianOplusXi.block<3, 3>(INDEX_P, INDEX_R) = skew(R_wbi_inv * (pos_j - pos_i - vel_i * T_ + 
															0.5 * g_ * T_ * T_));
		_jacobianOplusXi.block<3, 3>(INDEX_P, INDEX_V) = - R_wbi_inv * T_;
		_jacobianOplusXi.block<3, 3>(INDEX_P, INDEX_A) = - J_.block<3, 3>(INDEX_P, INDEX_A);
		_jacobianOplusXi.block<3, 3>(INDEX_P, INDEX_G) = - J_.block<3, 3>(INDEX_P, INDEX_G);
		// 1.2 对j时刻 位置
		_jacobianOplusXj.block<3, 3>(INDEX_P, INDEX_P) = R_wbi_inv;

		Eigen::Vector3d d_b_g_i = b_g_i - _measurement.block<3, 1>(INDEX_G, 0);
		Sophus::SO3d corrected_ORI = Sophus::SO3d::exp(_measurement.block<3, 1>(INDEX_R, 0)) * 
									Sophus::SO3d::exp(J_.block<3, 3>(INDEX_R, INDEX_G) * d_b_g_i);
		Eigen::Quaterniond h = (ori_j.inverse() * ori_i).unit_quaternion(), k = corrected_ORI.unit_quaternion();
		// 2.姿态残差雅可比
		// 2.1 对i时刻 姿态、陀螺仪bias
		/*Eigen::Vector3d hv = h.vec(), kv = k.vec();
		_jacobianOplusXi.block<3, 3>(INDEX_R, INDEX_R) = - (hv * kv.transpose() + (h.w() * I + skew(hv)) * 
														(k.w() * I - skew(kv)));
		
		h = (ori_j.inverse() * ori_i * corrected_ORI).unit_quaternion();
		hv = h.vec();
		_jacobianOplusXi.block<3, 3>(INDEX_R, INDEX_G) = - (h.w() * I + skew(hv)) * J_.block<3, 3>(INDEX_R, INDEX_G);

		// 2.2 对j时刻 姿态
		h = (corrected_ORI.inverse() * ori_i.inverse() * ori_j).unit_quaternion();
		hv = h.vec();
		_jacobianOplusXj.block<3, 3>(INDEX_R, INDEX_R) = h.w() * I + skew(hv);*/
		
		// 2.姿态残差雅可比 (基于李代数 Log-map 和 BCH 公式求导)
		Eigen::Vector3d e_R = _error.block<3, 1>(INDEX_R, 0); // 直接复用 computeError 中算好的残差
		
		// 近似计算右雅可比的逆和左雅可比的逆
		Eigen::Matrix3d Jr_inv = I + 0.5 * skew(e_R);
		Eigen::Matrix3d Jl_inv = I - 0.5 * skew(e_R);

		// 2.1 对i时刻 姿态、陀螺仪bias
		_jacobianOplusXi.block<3, 3>(INDEX_R, INDEX_R) = - Jr_inv * (ori_j.inverse() * ori_i).matrix();
		_jacobianOplusXi.block<3, 3>(INDEX_R, INDEX_G) = - Jl_inv * J_.block<3, 3>(INDEX_R, INDEX_G);

		// 2.2 对j时刻 姿态
		_jacobianOplusXj.block<3, 3>(INDEX_R, INDEX_R) = Jr_inv;


		// 3.速度残差雅可比
		// 3.1 对i时刻 姿态、速度、加速度计/陀螺仪bias
		_jacobianOplusXi.block<3, 3>(INDEX_V, INDEX_R) = skew(R_wbi_inv * (vel_j - vel_i + g_ * T_));
		_jacobianOplusXi.block<3, 3>(INDEX_V, INDEX_V) = - R_wbi_inv;
		_jacobianOplusXi.block<3, 3>(INDEX_V, INDEX_A) = - J_.block<3, 3>(INDEX_V, INDEX_A);
		_jacobianOplusXi.block<3, 3>(INDEX_V, INDEX_G) = - J_.block<3, 3>(INDEX_V, INDEX_G);
		// 3.2 对j时刻 速度
		_jacobianOplusXj.block<3, 3>(INDEX_V, INDEX_V) = R_wbi_inv;

		// 4.加速度计bias残差雅可比
		// 4.1 对i时刻
		_jacobianOplusXi.block<3, 3>(INDEX_A, INDEX_A) = - I;
		// 4.2 对j时刻
		_jacobianOplusXj.block<3, 3>(INDEX_A, INDEX_A) = I;
		
		// 5.陀螺仪bias残差雅可比
		// 5.1 对i时刻
		_jacobianOplusXi.block<3, 3>(INDEX_G, INDEX_G) = - I;
		// 5.2 对j时刻
		_jacobianOplusXj.block<3, 3>(INDEX_G, INDEX_G) = I;
	}

	void setT(const double &T) {
		T_ = T;
	}

	void setGravitiy(const Eigen::Vector3d &g) {
		g_ = g;
	}

	void setJacobian(const Eigen::MatrixXd &J) {
		J_ = J;
	}

    virtual void setMeasurement(const Vector15d& m) override {
		_measurement = m;
	}

	void updateMeasurement(
		const Eigen::Vector3d &d_b_a_i,
		const Eigen::Vector3d &d_b_g_i
	) {
		_measurement.block<3, 1>(INDEX_P, 0) += (
			J_.block<3, 3>(INDEX_P, INDEX_A)*d_b_a_i + J_.block<3, 3>(INDEX_P, INDEX_G)*d_b_g_i
		);
		_measurement.block<3, 1>(INDEX_R, 0) = (
			Sophus::SO3d::exp(_measurement.block<3, 1>(INDEX_R, 0)) * 
			Sophus::SO3d::exp(J_.block<3, 3>(INDEX_R, INDEX_G)*d_b_g_i)
		).log();
		_measurement.block<3, 1>(INDEX_V, 0) += (
			J_.block<3, 3>(INDEX_V, INDEX_A)*d_b_a_i + J_.block<3, 3>(INDEX_V, INDEX_G)*d_b_g_i
		);
	}

	virtual bool read(std::istream& is) override {
		double T;
		is >> T;

		Eigen::Vector3d g;
		is >> g.x() >> g.y() >> g.z();
		
		Vector15d v;
		is >> v(INDEX_P + 0) >> v(INDEX_P + 1) >> v(INDEX_P + 2)
		   >> v(INDEX_R + 0) >> v(INDEX_R + 1) >> v(INDEX_R + 2)
		   >> v(INDEX_V + 0) >> v(INDEX_V + 1) >> v(INDEX_V + 2)
		   >> v(INDEX_A + 0) >> v(INDEX_A + 1) >> v(INDEX_A + 2)
		   >> v(INDEX_G + 0) >> v(INDEX_G + 1) >> v(INDEX_G + 2);

		setT(T);
		setGravitiy(g);
    	setMeasurement(v);

		for (int i = 0; i < information().rows(); ++i) {
			for (int j = i; j < information().cols(); ++j) {
				is >> information()(i, j);
				// update cross-diagonal element:
				if (i != j) {
					information()(j, i) = information()(i, j);
				}
			}
		}

		return true;
	}

	virtual bool write(std::ostream& os) const override {
    	Vector15d v = _measurement;
		
		os << T_ << " ";

		os << g_.x() << " " << g_.y() << " " << g_.z() << " ";

		os << v(INDEX_P + 0) << " " <<v(INDEX_P + 1) << " " << v(INDEX_P + 2) << " "
		   << v(INDEX_R + 0) << " " <<v(INDEX_R + 1) << " " << v(INDEX_R + 2) << " "
		   << v(INDEX_V + 0) << " " <<v(INDEX_A + 1) << " " << v(INDEX_A + 2) << " "
		   << v(INDEX_A + 0) << " " <<v(INDEX_V + 1) << " " << v(INDEX_V + 2) << " "
		   << v(INDEX_G + 0) << " " <<v(INDEX_G + 1) << " " << v(INDEX_G + 2) << " ";

		for (int i = 0; i < information().rows(); ++i)
			for (int j = i; j < information().cols(); ++j)
				os << " " << information()(i, j);

		return os.good();
	}

private:
	double T_ = 0.0;

	Eigen::Vector3d g_ = Eigen::Vector3d::Zero();

	Eigen::MatrixXd J_;
};

} // namespace g2o

#endif // LIDAR_LOCALIZATION_MODELS_GRAPH_OPTIMIZER_G2O_EDGE_EDGE_PRVAG_IMU_PRE_INTEGRATION_HPP_
